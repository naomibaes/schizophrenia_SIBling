#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AMOD extractor (surface/lemma toggle + decade summary + diagnostics)

Counts prenominal adjective modifiers (`amod`) of a TARGET head token per YEAR.
- Head match: surface OR lemma equals TARGET (case-insensitive)
- Modifier: any child with dep_ == 'amod' and occurring BEFORE the head
- No POS gating (robust to trf/POS issues)

Outputs:
  1) amod_<target>_year_count_<corpus>.csv
  2) amod_<target>_top50_by_decade_<corpus>.csv
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Tuple, List

import pandas as pd
import spacy

# --------------- CLI ----------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Count prenominal amods of a TARGET per year (with decade summary).")
    p.add_argument("--input", required=True, help="Path to input CSV.")
    p.add_argument("--outdir", required=True, help="Directory for output CSVs.")
    p.add_argument("--corpus-name", default="usnews", help="Name used in output filenames.")
    p.add_argument("--target", required=True, help="Head noun to match (e.g., schizophrenia).")

    p.add_argument("--year-col", default="year", help="Year column in the CSV.")
    p.add_argument("--text-col", default="raw_sent", help="Text column in the CSV.")

    p.add_argument("--chunk-rows", type=int, default=5000, help="CSV chunksize.")
    p.add_argument("--batch-size", type=int, default=128, help="spaCy nlp.pipe batch size.")

    p.add_argument("--spacy-model", default="en_core_web_trf", help="spaCy model name or path.")
    p.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="Prefer GPU automatically, or force gpu/cpu.")
    p.add_argument("--use-lemma", action="store_true",
                   help="If set, output adjective lemmas (enables lemmatizer).")

    p.add_argument("--debug", type=int, default=10,
                   help="Print up to N example amod matches while running (0 = off).")
    p.add_argument("--peek", type=int, default=10,
                   help="If no hits yet, print up to N token-level peeks from target-containing docs.")
    return p.parse_args()


# --------------- spaCy Load ----------------
def prefer_gpu(choice: str) -> bool:
    if choice == "gpu":
        return spacy.prefer_gpu()
    if choice == "cpu":
        return False
    return spacy.prefer_gpu()  # auto


def load_nlp(model: str, device_choice: str, use_lemma: bool) -> spacy.language.Language:
    gpu = prefer_gpu(device_choice)
    print("[info] Using GPU" if gpu else "[info] Using CPU", flush=True)

    # Keep only what we need; include lemmatizer iff requested
    exclude = ["ner", "textcat", "senter"]
    if not use_lemma:
        exclude += ["lemmatizer", "attribute_ruler"]

    nlp = spacy.load(model, exclude=exclude)
    print(f"[info] Pipeline: {nlp.pipe_names}", flush=True)
    assert "parser" in nlp.pipe_names, "Loaded pipeline must include 'parser'."
    return nlp


# -------- head+amod Logic --------
def extract_amods(doc: spacy.tokens.Doc, target_lc: str, use_lemma: bool) -> List[str]:
    """
    Return lowercased adjectives that:
      - modify a head token whose TEXT or LEMMA matches target_lc
      - child dep_ == 'amod'
      - child occurs BEFORE the head (prenominal; no strict adjacency)
    """
    hits: List[str] = []
    for head in doc:
        ht = head.text.lower()
        hl = head.lemma_.lower()
        if not (ht == target_lc or hl == target_lc):
            continue
        for ch in head.children:
            if ch.dep_ == "amod" and ch.i < head.i:
                w = (ch.lemma_ if use_lemma else ch.text).lower()
                hits.append(w)
    return hits


# ------- Main ---------------
def main() -> None:
    a = parse_args()

    # Prove we're running the edited file
    try:
        print(f"[info] Script : {os.path.abspath(__file__)}")
        print(f"[info] SHA   : {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]}", flush=True)
    except Exception:
        pass

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    target = a.target.strip().lower()
    print(f"[info] Input : {a.input}")
    print(f"[info] Target: {target}")

    nlp = load_nlp(a.spacy_model, a.device, a.use_lemma)

    counts: Counter[Tuple[int, str]] = Counter()
    total_rows = 0
    shown = 0
    printed_peeks = 0

    # Keep valid adjectives: alphabetic or hyphenated alphabetic
    # e.g., "severe", "chronic", "treatment-resistant"
    VALID_ADJ_RE = re.compile(r"^[A-Za-z]+(?:-[A-Za-z]+)*$")

    contain_pat = re.compile(rf"\b({re.escape(target)})\b", flags=re.IGNORECASE)
    reader = pd.read_csv(a.input, chunksize=a.chunk_rows, keep_default_na=False)

    from tqdm import tqdm
    for chunk in tqdm(reader, desc="AMOD parsing", unit="chunk"):
        if a.text_col not in chunk.columns or a.year_col not in chunk.columns:
            raise KeyError(f"Missing columns: {a.text_col}, {a.year_col}")

        # Prefilter rows that contain the target at ALL (saves parsing)
        pre = chunk[a.text_col].astype(str).str.contains(contain_pat, na=False)
        n_have = int(pre.sum())
        print(f"[info] chunk rows with target='{a.target}': {n_have}", flush=True)

        texts = chunk.loc[pre, a.text_col].astype(str).tolist()
        years_raw = chunk.loc[pre, a.year_col]
        years: List[int] = []
        for y in years_raw.to_list():
            try:
                years.append(int(y))
            except Exception:
                years.append(None)

        total_rows += len(texts)

        for doc, yr in zip(nlp.pipe(texts, batch_size=a.batch_size), years):
            if yr is None:
                continue
            mods = extract_amods(doc, target, a.use_lemma)
            if mods:
                for w in mods:
                    # filter invalid adjectives here
                    if VALID_ADJ_RE.match(w):
                        counts[(yr, w)] += 1
                if a.debug and shown < a.debug:
                    print(f"[ex] year={yr} amods={mods} :: {doc.text}", flush=True)
                    shown += 1
            elif not counts and printed_peeks < a.peek:
                # peek: show how spaCy is attaching the target
                for tok in doc:
                    if tok.text.lower() == target:
                        amods_here = [c.text for c in tok.children if c.dep_ == "amod"]
                        print(
                            f"[peek] head='{tok.text}' pos='{tok.pos_}' lemma='{tok.lemma_}' "
                            f"children_amod={amods_here} :: {doc.text}",
                            flush=True,
                        )
                        printed_peeks += 1
                        break

    # --- Write outputs (underscore names) ---
    df_year = pd.DataFrame(
        [(yr, w, c, a.target) for (yr, w), c in counts.items()],
        columns=["year", "word", "count", "term"],
    )

    outfile_year = outdir / f"amod_{a.target}_year_count_{a.corpus_name}.csv"
    if not df_year.empty:
        # ensure only valid adjectives survive (second pass safety)
        df_year = df_year[df_year["word"].str.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)*")]
        df_year.sort_values(["year", "count"], ascending=[True, False]).to_csv(outfile_year, index=False)
    else:
        df_year.to_csv(outfile_year, index=False)

    # Top-50 by decade
    if not df_year.empty:
        df_dec = df_year.copy()
        df_dec["decade"] = (df_dec["year"] // 10) * 10
        agg = (
            df_dec.groupby(["decade", "word"], as_index=False)["count"]
            .sum()
            .sort_values(["decade", "count"], ascending=[True, False])
        )
        top50 = agg.groupby("decade", group_keys=False).head(50).copy()
        top50["rank"] = (
            top50.groupby("decade")["count"]
            .rank(method="first", ascending=False)
            .astype(int)
        )
        top50["term"] = a.target
        top50 = top50[["decade", "rank", "word", "count", "term"]]
        outfile_dec = outdir / f"amod_{a.target}_top50_by_decade_{a.corpus_name}.csv"
        top50.to_csv(outfile_dec, index=False)
        print(f"[ok] Wrote decade summary: {outfile_dec}")
    else:
        print("[info] No counts collected; skipped decade summary.")

    if counts:
        print("[debug] first counts:", list(counts.items())[:10], flush=True)
    else:
        print("[debug] no hits collected", flush=True)

    print(
        f"\n[ok] Processed {total_rows} target-containing rows; "
        f"unique (year,word)={len(counts)}. "
        f"\nWrote: {outfile_year}\n"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[fatal] {e}", file=sys.stderr)
        sys.exit(2)
