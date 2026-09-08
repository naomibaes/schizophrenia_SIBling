#!/usr/bin/env python3
# 3_step2_top-ranked_cooccurrences_decade_stopwords_cli.py
# Authors: Naomi Baes & ChatGPT

import argparse
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Aggregate yearly cooccurrence CSVs into decade-level top-N, "
            "optionally filtering stopwords."
        )
    )

    def decade_arg(x: str) -> int:
        d = int(x)
        if d % 10 != 0:
            raise argparse.ArgumentTypeError(
                f"Decade must be a multiple of 10 (got {d}). Example: 1980"
            )
        return d

    p.add_argument(
        "--input-dir",
        required=True,
        help="Folder containing files like '1987_cooccurrences.csv'.",
    )
    p.add_argument(
        "--output-dir",
        required=True,
        help="Folder to write the final CSV into (created if missing).",
    )
    p.add_argument(
        "--target",
        required=True,
        help="Target label used only to name the output file (e.g., schizophrenia).",
    )
    p.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="How many top cooccurrences per decade to keep (default: 10).",
    )
    p.add_argument(
        "--stopwords-file",
        default="input/english.txt",
        help="Text file with one stopword per line (default: input/english.txt).",
    )
    p.add_argument(
        "--year-pattern",
        default=r"(\d{4})_cooccurrences\.csv$",
        help=(
            r"Regex to extract the year from each filename "
            r"(default: '(\d{4})_cooccurrences\.csv$')."
        ),
    )

    # --- NEW: range filters (inclusive) ---
    p.add_argument(
        "--min-year",
        type=int,
        default=None,
        help="Only include files with extracted year >= this (inclusive).",
    )
    p.add_argument(
        "--max-year",
        type=int,
        default=None,
        help="Only include files with extracted year <= this (inclusive).",
    )
    p.add_argument(
        "--min-decade",
        type=decade_arg,
        default=None,
        help="Only include decades >= this (inclusive). Example: 1980.",
    )
    p.add_argument(
        "--max-decade",
        type=decade_arg,
        default=None,
        help="Only include decades <= this (inclusive). Example: 2010.",
    )

    return p.parse_args()


def load_stopwords(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def extract_year_from_filename(fname: str, year_re: re.Pattern) -> int | None:
    m = year_re.search(fname)
    return int(m.group(1)) if m else None


def get_decade(year: int) -> int:
    return (year // 10) * 10


def main():
    args = parse_args()

    # --- validate ranges ---
    if args.min_year is not None and args.max_year is not None and args.min_year > args.max_year:
        raise SystemExit("ERROR: --min-year must be <= --max-year")
    if args.min_decade is not None and args.max_decade is not None and args.min_decade > args.max_decade:
        raise SystemExit("ERROR: --min-decade must be <= --max-decade")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{args.target}_top_cooccurrences_by_decade_nostopwords.csv"
    year_re = re.compile(args.year_pattern)

    stop_words = load_stopwords(Path(args.stopwords_file))

    # --- Aggregate counts by decade ---
    decade_cooc = defaultdict(Counter)

    for fname in os.listdir(input_dir):
        if not fname.endswith("_cooccurrences.csv"):
            # still allow custom patterns via year_re, but skip obviously unrelated files
            continue

        year = extract_year_from_filename(fname, year_re)
        if year is None:
            continue

        # --- NEW: year-range filter ---
        if args.min_year is not None and year < args.min_year:
            continue
        if args.max_year is not None and year > args.max_year:
            continue

        decade = get_decade(year)

        # --- NEW: decade-range filter ---
        if args.min_decade is not None and decade < args.min_decade:
            continue
        if args.max_decade is not None and decade > args.max_decade:
            continue

        path = input_dir / fname

        with path.open("r", encoding="utf-8") as file:
            # skip header
            try:
                next(file)
            except StopIteration:
                continue

            for i, line in enumerate(file, start=2):
                parts = line.strip().split(",")
                if len(parts) != 2:
                    print(f"^ Skipped bad line {i} in {fname}")
                    continue

                cooccurrence = parts[0].strip().strip('"').lower()
                try:
                    count = int(parts[1])
                except ValueError:
                    print(f"^ Skipped non-integer count on line {i} in {fname}: {parts[1]!r}")
                    continue

                decade_cooc[decade][cooccurrence] += count

    # --- Build final top-N per decade, excluding stopwords & dashes ---
    rows: list[dict] = []
    for decade in sorted(decade_cooc):
        total = sum(decade_cooc[decade].values())

        filtered = {
            coll: cnt
            for coll, cnt in decade_cooc[decade].items()
            if coll not in stop_words and "-" not in coll
        }

        top = Counter(filtered).most_common(args.top_n)
        for coll, cnt in top:
            rows.append(
                {
                    "decade": decade,
                    "cooccurrence": coll,
                    "count": cnt,
                    "total_cooccurrences_decade": total,
                    "normalized_count": round(cnt / total, 6) if total else 0,
                }
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(output_file, index=False)
    print(f"✓ Saved: {output_file}")


if __name__ == "__main__":
    main()