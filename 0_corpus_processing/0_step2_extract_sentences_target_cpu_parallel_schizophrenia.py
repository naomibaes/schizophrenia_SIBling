#!/usr/bin/env python3
"""
Optimized sentence extraction + length stats with a hybrid full-doc / windowed approach.

Adds notebook-friendly progress bars (tqdm) for both phases.
Keeps the two outputs:
  - {input_basename}_sentences.csv
  - {input_basename}_length_stats.csv
"""

from __future__ import annotations
import os
import re
import time
import argparse
from math import ceil
from pathlib import Path
from typing import List, Tuple
from gc import collect as gc_collect
import csv

import pandas as pd
import spacy
from tqdm.auto import tqdm   # <- notebook/terminal-friendly progress bars

import multiprocessing as mp
try:
    mp.set_start_method("fork", force=True)  # enable worker spawn under Jupyter on Linux
except RuntimeError:
    pass

# ----------------
# CLI
# ----------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract target-matching sentences (with context) using spaCy with optional window fallback."
    )
    p.add_argument("--model", default="blank", help="spaCy model name or 'blank' (fastest; sentencizer only).")
    p.add_argument("--input", "-i", type=Path, required=True, help="Path to input TSV file")
    p.add_argument("--output-dir", "-o", type=Path, required=True, help="Directory for outputs")

    p.add_argument("--max-full-doc", type=int, default=12000,
                   help="Length threshold (chars) to fully parse; longer docs use windowing")
    p.add_argument("--window", type=int, default=500,
                   help="Half-window size (chars) around each target match for long docs")
    p.add_argument("--batch-size", type=int, default=256, help="spaCy nlp.pipe batch size")
    p.add_argument("--n-process", type=int, default=max(os.cpu_count() // 2, 1),
                   help="Processes for spaCy nlp.pipe")
    p.add_argument("--dense-switch", type=int, default=0,
                   help="Kept for backward-compat; ignored (we always window long docs).")
    p.add_argument("--prefilter", type=int, default=1,
                   help="Regex prefilter before spaCy (1=on, 0=off)")
    p.add_argument("--include-full-text", type=int, default=0,
                   help="Include full_article_text column in the output (0/1)")
    return p.parse_args()

# ----------------
# Helpers
# ----------------

def extract_target_term(path: Path) -> str:
    """Infer target term from filename prefix, e.g., 'schizophrenia_US_News.tsv' -> 'schizophrenia'."""
    return path.name.split("_")[0].lower()

def iter_chunks(seq, chunk_size: int):
    for i in range(0, len(seq), chunk_size):
        yield seq[i : i + chunk_size]

def merge_spans(spans: List[Tuple[int, int]], min_gap: int = 0) -> List[Tuple[int, int]]:
    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        ls, le = merged[-1]
        if s <= le + min_gap:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged

def load_sentencizer(name: str):
    """Load a minimal spaCy pipeline that can split sentences quickly."""
    if name.strip().lower() == "blank":
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp
    nlp = spacy.load(name, disable=[
        "ner","parser","tagger","lemmatizer","morphologizer","attribute_ruler","textcat"
    ])
    if "senter" not in nlp.pipe_names and "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")
    return nlp

WORD_RE = re.compile(r"\b\w+\b")
HTTP_PREFIXES = ("http", "www")

# ----------------
# Core
# ----------------

def extract_sentences_with_target(
    file_path: Path,
    nlp,
    output_dir: Path,
    max_full_doc: int,
    window: int,
    batch_size: int,
    n_process: int,
    prefilter: int,
    include_full_text: int,
):
    target = extract_target_term(file_path)
    print(f"\n🎯 Target term = '{target}'")
    start_all = time.time()

    # whole-word, case-insensitive
    target_re = re.compile(rf"\b{re.escape(target)}\b", flags=re.IGNORECASE)

    # 1) Load corpus (needed columns only)
    print("📥 Reading corpus …")
    meta_cols = ["id","title","publisher","source_type","pub_province","year"]
    use = meta_cols + ["text"]
    try:
        df = pd.read_csv(file_path, sep="\t", usecols=use, engine="pyarrow")
    except Exception:
        df = pd.read_csv(file_path, sep="\t", usecols=use)
    df.fillna("", inplace=True)

    for c in use:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    records = df[use].to_dict(orient="records")
    total_docs = len(records)
    print(f"🧾 Processing {total_docs} documents …")

    # 2) Split + prefilter
    texts_short, metas_short, long_docs = [], [], []
    skipped_by_prefilter = 0

    for rec in records:
        raw = rec["text"].strip()
        if not raw:
            continue
        if prefilter and not target_re.search(raw):
            skipped_by_prefilter += 1
            continue
        if len(raw) <= max_full_doc:
            texts_short.append(raw)
            metas_short.append(rec)
        else:
            long_docs.append((rec, raw))

    print(f"[stats] short_docs={len(texts_short)} | long_docs={len(long_docs)} | "
          f"skipped_by_prefilter={skipped_by_prefilter}")

    # 3) Prepare outputs (stream to CSV)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = file_path.name.replace(".tsv", "")
    sent_file = output_dir / f"{base}_sentences.csv"

    sent_fields = meta_cols + [
        "raw_sent","sentence_len","sentence_word_len",
        "article_len","article_word_len"
    ]
    if include_full_text:
        sent_fields.append("full_article_text")

    out_f = open(sent_file, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=sent_fields)
    writer.writeheader()

    # 3A) SHORT DOCS with progress bar
    CHUNK_DOCS = max(5000, batch_size * 8)
    total_chunks = (len(metas_short) + CHUNK_DOCS - 1) // CHUNK_DOCS
    for start in tqdm(range(0, len(metas_short), CHUNK_DOCS),
                      total=total_chunks,
                      desc=f"Short docs (chunks of {CHUNK_DOCS})",
                      unit="chunk"):
        m_chunk = metas_short[start:start+CHUNK_DOCS]
        t_chunk = texts_short[start:start+CHUNK_DOCS]
        for rec, doc in zip(
            m_chunk,
            nlp.pipe(t_chunk, batch_size=batch_size, n_process=n_process)
        ):
            for s in doc.sents:
                sent = s.text.strip()
                if not target_re.search(sent):
                    continue
                if sent.lower().startswith(HTTP_PREFIXES):
                    continue
                words = WORD_RE.findall(sent)
                if len(words) <= 1:
                    continue

                row = {k: rec[k] for k in meta_cols}
                row.update({
                    "raw_sent": sent,
                    "sentence_len": len(sent),
                    "sentence_word_len": len(words),
                    "article_len": len(rec["text"]),
                    "article_word_len": len(WORD_RE.findall(rec["text"])),
                })
                if include_full_text:
                    row["full_article_text"] = rec["text"]
                writer.writerow(row)

    # 3B) LONG DOCS: windowed snippets (with progress bar)
    SNIPPET_CHUNK = max(4000, batch_size * 16)
    for rec, raw in tqdm(long_docs, desc="Long docs + snippets", unit="doc"):
        matches = list(target_re.finditer(raw))
        if not matches:
            continue

        spans = [(max(m.start() - window, 0),
                  min(m.end() + window, len(raw))) for m in matches]
        merged_spans = merge_spans(spans)

        snippet_buf, meta_buf = [], []
        def flush():
            nonlocal snippet_buf, meta_buf
            if not snippet_buf:
                return
            for r_meta, r_raw, subdoc in zip(
                meta_buf, [raw]*len(snippet_buf),
                nlp.pipe(snippet_buf, batch_size=batch_size, n_process=n_process)
            ):
                for sent_span in subdoc.sents:
                    sent = sent_span.text.strip()
                    if not target_re.search(sent):
                        continue
                    if sent.lower().startswith(HTTP_PREFIXES):
                        continue
                    words = WORD_RE.findall(sent)
                    if len(words) <= 1:
                        continue

                    row = {k: r_meta[k] for k in meta_cols}
                    row.update({
                        "raw_sent": sent,
                        "sentence_len": len(sent),
                        "sentence_word_len": len(words),
                        "article_len": len(raw),
                        "article_word_len": len(WORD_RE.findall(raw)),
                    })
                    if include_full_text:
                        row["full_article_text"] = raw
                    writer.writerow(row)
            snippet_buf = []
            meta_buf = []
            gc_collect()

        for s, e in merged_spans:
            snippet_buf.append(raw[s:e])
            meta_buf.append(rec)
            if len(snippet_buf) >= SNIPPET_CHUNK:
                flush()
        flush()

    out_f.close()
    elapsed = time.time() - start_all
    print(f"✅ Extraction complete in {elapsed:,.2f}s -> {sent_file}")

    # 4) Compute length stats in a small second pass
    compute_and_save_stats(sent_file, output_dir, base)

def compute_and_save_stats(sent_file: Path, output_dir: Path, base: str):
    if not sent_file.exists():
        stats_df = pd.DataFrame([{
            "sentence_len_min": None, "sentence_len_med": None, "sentence_len_mean": None, "sentence_len_sd": None, "sentence_len_max": None,
            "sentence_word_min": None, "sentence_word_med": None, "sentence_word_mean": None, "sentence_word_sd": None, "sentence_word_max": None,
            "article_len_min": None, "article_len_med": None, "article_len_mean": None, "article_len_sd": None, "article_len_max": None,
            "article_word_min": None, "article_word_med": None, "article_word_mean": None, "article_word_sd": None, "article_word_max": None,
            "n_sentences": 0, "n_articles": 0
        }])
    else:
        use = ["id","sentence_len","sentence_word_len","article_len","article_word_len"]
        try:
            df_out = pd.read_csv(sent_file, usecols=use, engine="pyarrow")
        except Exception:
            df_out = pd.read_csv(sent_file, usecols=use)

        if len(df_out):
            stats_df = pd.DataFrame([{
                "sentence_len_min": df_out["sentence_len"].min(),
                "sentence_len_med": df_out["sentence_len"].median(),
                "sentence_len_mean": df_out["sentence_len"].mean(),
                "sentence_len_sd": df_out["sentence_len"].std(),
                "sentence_len_max": df_out["sentence_len"].max(),

                "sentence_word_min": df_out["sentence_word_len"].min(),
                "sentence_word_med": df_out["sentence_word_len"].median(),
                "sentence_word_mean": df_out["sentence_word_len"].mean(),
                "sentence_word_sd": df_out["sentence_word_len"].std(),
                "sentence_word_max": df_out["sentence_word_len"].max(),

                "article_len_min": df_out["article_len"].min(),
                "article_len_med": df_out["article_len"].median(),
                "article_len_mean": df_out["article_len"].mean(),
                "article_len_sd": df_out["article_len"].std(),
                "article_len_max": df_out["article_len"].max(),

                "article_word_min": df_out["article_word_len"].min(),
                "article_word_med": df_out["article_word_len"].median(),
                "article_word_mean": df_out["article_word_len"].mean(),
                "article_word_sd": df_out["article_word_len"].std(),
                "article_word_max": df_out["article_word_len"].max(),

                "n_sentences": len(df_out),
                "n_articles": df_out["id"].nunique(),
            }])
        else:
            stats_df = pd.DataFrame([{
                "sentence_len_min": None, "sentence_len_med": None, "sentence_len_mean": None, "sentence_len_sd": None, "sentence_len_max": None,
                "sentence_word_min": None, "sentence_word_med": None, "sentence_word_mean": None, "sentence_word_sd": None, "sentence_word_max": None,
                "article_len_min": None, "article_len_med": None, "article_len_mean": None, "article_len_sd": None, "article_len_max": None,
                "article_word_min": None, "article_word_med": None, "article_word_mean": None, "article_word_sd": None, "article_word_max": None,
                "n_sentences": 0, "n_articles": 0
            }])

    stats_file = output_dir / f"{base}_length_stats.csv"
    stats_df.to_csv(stats_file, index=False)
    print(f"📊 Saved length stats -> {stats_file}")

# ----------------
# Entry
# ----------------

def main():
    args = parse_args()
    print("\n🧰  Config:")
    for k, v in vars(args).items():
        print(f"  {k:16}: {v}")

    print("\n📦 Loading spaCy model …", flush=True)
    nlp = load_sentencizer(args.model)
    print("✅ Model ready.\n", flush=True)

    extract_sentences_with_target(
        file_path=args.input,
        nlp=nlp,
        output_dir=args.output_dir,
        max_full_doc=args.max_full_doc,
        window=args.window,
        batch_size=args.batch_size,
        n_process=args.n_process,
        prefilter=args.prefilter,
        include_full_text=args.include_full_text,
    )

if __name__ == "__main__":
    main()
