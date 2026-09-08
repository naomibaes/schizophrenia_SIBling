#!/usr/bin/env python3
# 3_step2_top-ranked_cooccurrences_decade_stopwords.py
# Authors: Naomi Baes & ChatGPT

import argparse
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def parse_year_bins(spec: str) -> list[tuple[int, int, str]]:
    """
    Parse a comma-separated list of inclusive ranges into bins:
      "1985-1994,1995-2004" -> [(1985,1994,"1985-1994"), (1995,2004,"1995-2004")]

    Rules:
      - ranges must be YYYY-YYYY
      - bins must NOT overlap (gaps are ok)
      - labels default to "start-end"
    """
    bins: list[tuple[int, int, str]] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue

        m = re.fullmatch(r"(\d{4})\s*-\s*(\d{4})", item)
        if not m:
            raise argparse.ArgumentTypeError(
                f"Bad --year-bins entry {item!r}. Expected format like 1985-1994."
            )

        start = int(m.group(1))
        end = int(m.group(2))
        if start > end:
            raise argparse.ArgumentTypeError(
                f"Bad --year-bins entry {item!r}: start year > end year."
            )

        label = f"{start}-{end}"
        bins.append((start, end, label))

    if not bins:
        raise argparse.ArgumentTypeError("--year-bins was provided but no valid ranges were parsed.")

    # sort + check overlaps
    bins.sort(key=lambda x: x[0])
    prev_start, prev_end, prev_label = bins[0]
    for start, end, label in bins[1:]:
        if start <= prev_end:
            raise argparse.ArgumentTypeError(
                f"--year-bins ranges overlap: {prev_label} overlaps with {label}."
            )
        prev_start, prev_end, prev_label = start, end, label

    return bins


def year_to_bin_label(year: int, bins: list[tuple[int, int, str]]) -> str | None:
    for start, end, label in bins:
        if start <= year <= end:
            return label
    return None


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Aggregate yearly cooccurrence CSVs into decade-level (or custom-bin) top-N, "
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
        help="How many top cooccurrences per period to keep (default: 10).",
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

    # Optional filters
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

    # NEW: custom bins override decade grouping
    p.add_argument(
        "--year-bins",
        type=parse_year_bins,
        default=None,
        help=(
            "Comma-separated inclusive year ranges to use instead of decades, e.g. "
            '"1985-1994,1995-2004,2005-2009,2010-2014,2015-2019,2020-2025". '
            "Years not covered by any bin are skipped."
        ),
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

    # validate ranges
    if args.min_year is not None and args.max_year is not None and args.min_year > args.max_year:
        raise SystemExit("ERROR: --min-year must be <= --max-year")
    if args.min_decade is not None and args.max_decade is not None and args.min_decade > args.max_decade:
        raise SystemExit("ERROR: --min-decade must be <= --max-decade")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Choose output name based on grouping mode (avoid overwriting your decade output)
    if args.year_bins is not None:
        output_file = output_dir / f"{args.target}_top_cooccurrences_by_yearbins_nostopwords.csv"
    else:
        output_file = output_dir / f"{args.target}_top_cooccurrences_by_decade_nostopwords.csv"

    year_re = re.compile(args.year_pattern)
    stop_words = load_stopwords(Path(args.stopwords_file))

    # Aggregate counts by period label
    # - decade mode: label is an int like 1990
    # - bins mode: label is a str like "1985-1994"
    period_cooc = defaultdict(Counter)

    for fname in os.listdir(input_dir):
        if not fname.endswith("_cooccurrences.csv"):
            continue

        year = extract_year_from_filename(fname, year_re)
        if year is None:
            continue

        # year-range filter
        if args.min_year is not None and year < args.min_year:
            continue
        if args.max_year is not None and year > args.max_year:
            continue

        # decide period label
        if args.year_bins is not None:
            period = year_to_bin_label(year, args.year_bins)
            if period is None:
                continue
        else:
            decade = get_decade(year)
            # decade-range filter
            if args.min_decade is not None and decade < args.min_decade:
                continue
            if args.max_decade is not None and decade > args.max_decade:
                continue
            period = decade  # keep old behavior (ints)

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

                period_cooc[period][cooccurrence] += count

    # Build final top-N per period, excluding stopwords & dashes
    rows: list[dict] = []

    # Sorting: decade ints sort naturally; bin labels sort lexicographically but start with YYYY so ok.
    for period in sorted(period_cooc, key=lambda x: (x if isinstance(x, int) else int(str(x)[:4]))):
        total = sum(period_cooc[period].values())

        filtered = {
            coll: cnt
            for coll, cnt in period_cooc[period].items()
            if coll not in stop_words and "-" not in coll
        }

        top = Counter(filtered).most_common(args.top_n)
        for coll, cnt in top:
            rows.append(
                {
                    # Keep column name 'decade' so your downstream pivot code still works.
                    # In bins mode, this will contain strings like "1985-1994".
                    "decade": period,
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