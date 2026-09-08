#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Batch-lemmatize a text column in a large CSV using spaCy (default: en_core_web_sm).
Reads the input CSV in chunks, processes with nlp.pipe (multi-process), and
writes out a new CSV with an added lemmatized column.

Example:
    python 1_step1_lemmatize_sentences_cpu-parallel.py \
        --input-file output/schizophrenia_US_News_sentences_cleaned.csv \
        --output-dir output \
        --in-col raw_sent \
        --out-col lemmatized_sent \
        --model en_core_web_sm \
        --disable ner,parser,textcat \
        --chunk-rows 5000 \
        --batch-size 500 \
        --n-procs -1
"""

import os
import csv
import time
import argparse
from typing import Iterable, List

import pandas as pd
import spacy
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch-lemmatize a CSV text column with spaCy in parallel.")
    p.add_argument("--input-file", required=True, help="Path to input CSV.")
    p.add_argument("--output-dir", default="output", help="Directory to write output CSV.")
    p.add_argument("--output-suffix", default="_lemmatized", help="Suffix added before .csv in output filename.")
    p.add_argument("--in-col", default="raw_sent", help="Name of the input text column.")
    p.add_argument("--out-col", default="lemmatized_sent", help="Name of the output lemmatized column.")
    p.add_argument("--model", default="en_core_web_sm", help="spaCy model to load.")
    p.add_argument("--disable", default="ner,parser,textcat",
                   help="Comma-separated pipeline components to disable (for speed).")
    p.add_argument("--chunk-rows", type=int, default=5000, help="Rows per pandas chunk.")
    p.add_argument("--batch-size", type=int, default=500, help="spaCy nlp.pipe batch size per process.")
    p.add_argument("--n-procs", type=int, default=-1,
                   help="Number of worker processes for spaCy. -1 = use all but one core; 1 = single process.")
    p.add_argument("--sep", default=",", help="CSV delimiter for input and output.")
    p.add_argument("--encoding", default="utf-8", help="File encoding.")
    p.add_argument("--lowercase", action="store_true", default=True, help="Lowercase lemmas/text when writing.")
    p.add_argument("--no-lowercase", dest="lowercase", action="store_false", help="Disable lowercasing.")
    p.add_argument("--filter-stop-punct-space", action="store_true", default=True,
                   help="Remove stopwords, punctuation, and spaces.")
    p.add_argument("--keep-all-tokens", dest="filter_stop_punct_space", action="store_false",
                   help="Keep all tokens (no filtering).")
    p.add_argument("--progress", action="store_true", default=True, help="Show progress bars.")
    p.add_argument("--no-progress", dest="progress", action="store_false", help="Hide progress bars.")
    return p.parse_args()


def resolve_n_procs(n_procs: int) -> int:
    if n_procs == -1:
        # use all but one core (min 1)
        return max(1, (os.cpu_count() or 2) - 1)
    return max(1, n_procs)


def build_nlp(model_name: str, disable: List[str], n_procs: int) -> spacy.Language:
    print(f"[Info] Loading spaCy model: {model_name} (n_process={n_procs}) …")
    nlp = spacy.load(model_name, disable=disable)
    print(f"[Info] Components active: {nlp.pipe_names}")
    return nlp


def lemmatize_doc(
    doc: spacy.tokens.Doc,
    lowercase: bool = True,
    filter_stop_punct_space: bool = True,
) -> str:
    """Return a whitespace-joined lemma string (optionally filtered/normalized)."""
    pieces: List[str] = []
    for t in doc:
        if filter_stop_punct_space and (t.is_stop or t.is_punct or t.is_space):
            continue
        token_text = t.lemma_ if t.lemma_ else t.text
        token_text = token_text.lower() if lowercase else token_text
        pieces.append(token_text)
    return " ".join(pieces)


def process_chunk(
    nlp: spacy.Language,
    texts: Iterable[str],
    batch_size: int,
    n_procs: int,
    lowercase: bool,
    filter_stop_punct_space: bool,
) -> List[str]:
    # nlp.pipe supports parallelism with n_process>1
    outputs: List[str] = []
    for doc in nlp.pipe(
        texts,
        batch_size=batch_size,
        n_process=n_procs,
        disable=[],  # components already disabled at load time
    ):
        outputs.append(
            lemmatize_doc(doc, lowercase=lowercase, filter_stop_punct_space=filter_stop_punct_space)
        )
    return outputs


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    n_procs = resolve_n_procs(args.n_procs)
    disable = [c.strip() for c in args.disable.split(",") if c.strip()]

    out_path = os.path.join(
        args.output_dir,
        os.path.basename(args.input_file).replace(".csv", f"{args.output_suffix}.csv"),
    )

    csv_kwargs = dict(sep=args.sep, quoting=csv.QUOTE_MINIMAL)

    nlp = build_nlp(args.model, disable, n_procs)

    start = time.time()
    header_written = False
    total_rows = 0
    chunk_idx = 0

    # Stream read → process → stream write
    reader = pd.read_csv(
        args.input_file,
        chunksize=args.chunk_rows,
        sep=args.sep,
        encoding=args.encoding,
        dtype=str,              # ensures we can .astype(str) safely
        keep_default_na=False,  # avoid NaN -> 'nan'
    )

    open_mode = "w"
    with open(out_path, open_mode, encoding=args.encoding, newline="") as fout:
        for chunk in tqdm(reader, desc="Chunks", unit="chunk", disable=not args.progress):
            chunk_idx += 1

            if args.in_col not in chunk.columns:
                raise ValueError(f"Input column '{args.in_col}' not found in chunk {chunk_idx}.")

            texts = chunk[args.in_col].astype(str).tolist()

            lemmas = process_chunk(
                nlp=nlp,
                texts=texts,
                batch_size=args.batch_size,
                n_procs=n_procs,
                lowercase=args.lowercase,
                filter_stop_punct_space=args.filter_stop_punct_space,
            )

            chunk[args.out_col] = lemmas

            # Write incrementally to reduce memory footprint
            chunk.to_csv(fout, header=not header_written, index=False, **csv_kwargs)
            header_written = True
            total_rows += len(chunk)

            print(f"[✓] Chunk {chunk_idx} saved • +{len(chunk)} rows • Total: {total_rows}")

    elapsed_min = (time.time() - start) / 60.0
    print(f"\n[Finished] Lemmatized {total_rows} rows in {elapsed_min:.1f} min → {out_path}")


if __name__ == "__main__":
    main()
