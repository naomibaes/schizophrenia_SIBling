#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
POS diagnostic for target term usage in a corpus.

Purpose:
- Count how often a target term (e.g., "schizophrenic") is tagged as ADJ vs NOUN
- Summarize counts overall and by year
- Save example sentences for quick manual inspection

Input assumptions:
- CSV with a text column and a year column
- One row per sentence/snippet

Example:
python pos_diagnostic_target.py \
  --input /path/to/us_news_schizophrenia.csv \
  --outdir /path/to/output \
  --target schizophrenic \
  --text-col raw_sent \
  --year-col year \
  --spacy-model en_core_web_trf \
  --device auto \
  --use-lemma
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Tuple

import pandas as pd
import spacy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnostic: count target POS usage (ADJ vs NOUN etc.)")
    p.add_argument("--input", required=True, help="Path to input CSV.")
    p.add_argument("--outdir", required=True, help="Directory for outputs.")
    p.add_argument("--target", required=True, help="Target term to inspect, e.g. schizophrenic")
    p.add_argument("--text-col", default="raw_sent", help="Text column in CSV.")
    p.add_argument("--year-col", default="year", help="Year column in CSV.")
    p.add_argument("--chunk-rows", type=int, default=5000, help="CSV chunk size.")
    p.add_argument("--batch-size", type=int, default=128, help="spaCy pipe batch size.")
    p.add_argument("--spacy-model", default="en_core_web_trf", help="spaCy model name/path.")
    p.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="Prefer GPU automatically, or force gpu/cpu.")
    p.add_argument("--use-lemma", action="store_true",
                   help="Match target by token lemma as well as text.")
    p.add_argument("--examples-per-class", type=int, default=25,
                   help="Max examples to save per POS/dependency class.")
    return p.parse_args()


def prefer_gpu(choice: str) -> bool:
    if choice == "gpu":
        return spacy.prefer_gpu()
    if choice == "cpu":
        return False
    return spacy.prefer_gpu()


def load_nlp(model: str, device_choice: str) -> spacy.language.Language:
    gpu = prefer_gpu(device_choice)
    print("[info] Using GPU" if gpu else "[info] Using CPU", flush=True)

    # Keep parser because dependency role may be helpful in diagnostics
    # Keep tagger/morphologizer for POS
    exclude = ["ner", "textcat", "senter"]
    nlp = spacy.load(model, exclude=exclude)
    print(f"[info] Pipeline: {nlp.pipe_names}", flush=True)

    required = {"parser"}
    missing = required - set(nlp.pipe_names)
    if missing:
        raise ValueError(f"Missing required spaCy components: {missing}")

    return nlp


def normalize_year(value) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def token_matches(tok, target_lc: str, use_lemma: bool) -> bool:
    if tok.text.lower() == target_lc:
        return True
    if use_lemma and tok.lemma_.lower() == target_lc:
        return True
    return False


def main() -> None:
    a = parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    target = a.target.strip().lower()
    print(f"[info] Input : {a.input}", flush=True)
    print(f"[info] Target: {target}", flush=True)

    nlp = load_nlp(a.spacy_model, a.device)

    # Overall counters
    pos_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    dep_counts: Counter[str] = Counter()
    pos_dep_counts: Counter[Tuple[str, str]] = Counter()

    # By year
    yearly_pos_counts: DefaultDict[int, Counter[str]] = defaultdict(Counter)

    # Example sentences for quick manual inspection
    examples: DefaultDict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)

    total_rows = 0
    total_target_tokens = 0
    rows_with_target = 0

    reader = pd.read_csv(a.input, chunksize=a.chunk_rows, keep_default_na=False)

    for chunk_idx, chunk in enumerate(reader, start=1):
        if a.text_col not in chunk.columns or a.year_col not in chunk.columns:
            raise KeyError(f"Missing columns: {a.text_col}, {a.year_col}")

        texts = chunk[a.text_col].astype(str).tolist()
        years = [normalize_year(y) for y in chunk[a.year_col].tolist()]
        total_rows += len(texts)

        for doc, year in zip(nlp.pipe(texts, batch_size=a.batch_size), years):
            found_in_row = False

            for tok in doc:
                if not token_matches(tok, target, a.use_lemma):
                    continue

                found_in_row = True
                total_target_tokens += 1

                pos = tok.pos_
                tag = tok.tag_
                dep = tok.dep_

                pos_counts[pos] += 1
                tag_counts[tag] += 1
                dep_counts[dep] += 1
                pos_dep_counts[(pos, dep)] += 1

                if year is not None:
                    yearly_pos_counts[year][pos] += 1

                key = (pos, dep)
                if len(examples[key]) < a.examples_per_class:
                    examples[key].append({
                        "year": "" if year is None else str(year),
                        "token": tok.text,
                        "lemma": tok.lemma_,
                        "pos": pos,
                        "tag": tag,
                        "dep": dep,
                        "head": tok.head.text,
                        "sentence": doc.text
                    })

            if found_in_row:
                rows_with_target += 1

        print(f"[info] Finished chunk {chunk_idx}", flush=True)

    # -----------------------------
    # Write outputs
    # -----------------------------
    summary_rows = [{
        "target": target,
        "total_rows": total_rows,
        "rows_with_target": rows_with_target,
        "total_target_tokens": total_target_tokens,
        "adj_count": pos_counts.get("ADJ", 0),
        "noun_count": pos_counts.get("NOUN", 0),
        "proper_noun_count": pos_counts.get("PROPN", 0),
        "other_pos_count": sum(v for k, v in pos_counts.items() if k not in {"ADJ", "NOUN", "PROPN"})
    }]
    pd.DataFrame(summary_rows).to_csv(outdir / f"posdiag_{target}_summary.csv", index=False)

    pd.DataFrame(
        [{"pos": k, "count": v} for k, v in pos_counts.items()]
    ).sort_values("count", ascending=False).to_csv(
        outdir / f"posdiag_{target}_pos_counts.csv", index=False
    )

    pd.DataFrame(
        [{"tag": k, "count": v} for k, v in tag_counts.items()]
    ).sort_values("count", ascending=False).to_csv(
        outdir / f"posdiag_{target}_tag_counts.csv", index=False
    )

    pd.DataFrame(
        [{"dep": k, "count": v} for k, v in dep_counts.items()]
    ).sort_values("count", ascending=False).to_csv(
        outdir / f"posdiag_{target}_dep_counts.csv", index=False
    )

    pd.DataFrame(
        [{"pos": p, "dep": d, "count": c} for (p, d), c in pos_dep_counts.items()]
    ).sort_values("count", ascending=False).to_csv(
        outdir / f"posdiag_{target}_pos_dep_counts.csv", index=False
    )

    yearly_rows = []
    for year in sorted(yearly_pos_counts):
        year_counter = yearly_pos_counts[year]
        total = sum(year_counter.values())
        for pos, count in year_counter.items():
            yearly_rows.append({
                "year": year,
                "pos": pos,
                "count": count,
                "prop_within_target_tokens": count / total if total else 0.0
            })

    pd.DataFrame(yearly_rows).to_csv(
        outdir / f"posdiag_{target}_yearly_pos_counts.csv", index=False
    )

    example_rows = []
    for (pos, dep), items in examples.items():
        for item in items:
            example_rows.append(item)

    if example_rows:
        pd.DataFrame(example_rows).to_csv(
            outdir / f"posdiag_{target}_examples.csv", index=False
        )

    # -----------------------------
    # Console summary
    # -----------------------------
    print("\n[ok] Done.", flush=True)
    print(f"[ok] Total rows: {total_rows}", flush=True)
    print(f"[ok] Rows with target: {rows_with_target}", flush=True)
    print(f"[ok] Total target tokens: {total_target_tokens}", flush=True)

    print("\n[summary] POS counts:", flush=True)
    for pos, count in pos_counts.most_common():
        print(f"  {pos:>6} : {count}", flush=True)

    adj = pos_counts.get("ADJ", 0)
    noun = pos_counts.get("NOUN", 0)
    if total_target_tokens > 0:
        print(f"\n[summary] ADJ proportion : {adj / total_target_tokens:.3f}", flush=True)
        print(f"[summary] NOUN proportion: {noun / total_target_tokens:.3f}", flush=True)

    print("\n[summary] Top POS+DEP combinations:", flush=True)
    for (pos, dep), count in pos_dep_counts.most_common(10):
        print(f"  {pos:>6} + {dep:<10} : {count}", flush=True)

    print(f"\n[files] Wrote outputs to: {outdir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[fatal] {e}", file=sys.stderr)
        sys.exit(2)