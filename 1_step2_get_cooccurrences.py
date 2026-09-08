#!/usr/bin/env python3
# Authors: Naomi Baes and ChatGPT
"""
Extract 5-word-window co-occurrences around a target term per year.
- Target is inferred from the input filename (e.g., 'schizophrenia_*' -> 'schizophrenia')
- Input CSV must contain columns: 'lemmatized_sent', 'year'
- Outputs CSVs: <output-root>/<target>/<target>_<YEAR>_cooccurrences.csv
"""

import os
import re
import glob
import argparse
from collections import Counter
import pandas as pd


# --- Extract co-occurrences around the target word ---
def extract_contexts(sentence: str, target: str, window_size: int = 5):
    sentence = sentence.lower()
    target = target.lower()

    words = sentence.split()
    target_indices = [i for i, w in enumerate(words) if w == target]
    contexts = []
    for idx in target_indices:
        start = max(idx - window_size, 0)
        end = min(idx + window_size + 1, len(words))
        context_words = [words[i] for i in range(start, end) if i != idx]
        contexts.extend(context_words)
    return contexts


# --- Filter: letters only (no digits/symbols/hyphens) ---
def is_valid_word(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]+", token))


# --- Infer target from filename base ---
def infer_target_from_filebase(file_base: str) -> str:
    # default: everything before first underscore
    return file_base.split("_")[0]


def process_files(input_dir: str, output_root: str, single_file: str | None = None):
    os.makedirs(output_root, exist_ok=True)
    log_file_path = os.path.join(output_root, "warnings.log")

    # Decide which files to process
    files = [single_file] if single_file else glob.glob(f"{input_dir}/*_lemmatized.csv")

    for file_path in files:
        try:
            file_base = os.path.basename(file_path).replace(".csv", "")
            target = infer_target_from_filebase(file_base)

            # Per-target subfolder
            target_dir = os.path.join(output_root, target)
            os.makedirs(target_dir, exist_ok=True)

            # Read input
            df = pd.read_csv(file_path, delimiter=",")
            if "lemmatized_sent" not in df.columns or "year" not in df.columns:
                raise ValueError("Expected columns 'lemmatized_sent' and 'year' not found")

            # Group by year and count contexts
            for year, group in df.groupby("year"):
                context_counter = Counter()
                for _, row in group.iterrows():
                    sentence = str(row["lemmatized_sent"])
                    contexts = extract_contexts(sentence, target, window_size=5)
                    filtered = [w.lower() for w in contexts if is_valid_word(w)]
                    context_counter.update(filtered)

                # Write per-year output inside the target folder
                out_path = os.path.join(target_dir, f"{target}_{year}_cooccurrences.csv")
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write("cooccurrence,count\n")
                    for word, count in context_counter.items():
                        f.write(f"{word},{count}\n")
                print(f"✓ Written: {out_path}")

        except Exception as e:
            with open(log_file_path, "a", encoding="utf-8") as log:
                log.write(f"Error processing {file_path}: {e}\n")
            print(f"⚠ Error processing {file_path}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract windowed co-occurrences around a target term per year."
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="Process just this CSV (overrides --input-dir).",
    )
    parser.add_argument(
        "--input-dir",
        default="output",
        help="Directory with lemmatized CSVs (used if --input-file not given).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Root output directory (default: <input-dir>/cooccurrences_by_year or next to --input-file).",
    )
    args = parser.parse_args()

    # Default output root:
    if args.output_dir:
        output_root = args.output_dir
    elif args.input_file:
        output_root = os.path.join(os.path.dirname(args.input_file), "cooccurrences_by_year")
    else:
        output_root = os.path.join(args.input_dir, "cooccurrences_by_year")

    process_files(args.input_dir, output_root, single_file=args.input_file)


if __name__ == "__main__":
    main()
