#!/usr/bin/env python3
"""
Match co-occurrence decade/bins script, but for LONG amod CSV input.

This script:
  - reads a LONG CSV: year, word, count, term
  - assigns each row to a custom year-bin (or skips if not covered)
  - sums RAW counts within each bin (same as cooccurrence script behavior)
  - filters stopwords and hyphenated tokens
  - outputs top-N per bin
  - computes normalized_count = count / total_in_bin

Output columns intentionally match your cooccurrence script:
  decade, cooccurrence, count, total_cooccurrences_decade, normalized_count

Example:
  python 3_step2_top-ranked_amod_yearbins_stopwords.py \
    --input-csv output/intensity_index/amod_schizophrenia_year_count_usnews.csv \
    --output-dir output/intensity_index \
    --target schizophrenia_amod \
    --top-n 20 \
    --stopwords-file ../resources/english.txt \
    --year-bins "1985-1994,1995-2004,2005-2009,2010-2014,2015-2019,2020-2025" \
    --term-filter schizophrenic
"""

import argparse
import re
from pathlib import Path

import pandas as pd


def parse_year_bins(spec: str) -> list[tuple[int, int, str]]:
    """
    "1985-1994,1995-2004" -> [(1985,1994,"1985-1994"), (1995,2004,"1995-2004")]
    Inclusive ranges; must not overlap.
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


def load_stopwords(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def parse_args():
    p = argparse.ArgumentParser(
        description="Aggregate LONG amod CSV into custom year bins (non-stratified), optionally filtering stopwords."
    )

    p.add_argument("--input-csv", required=True, help="Path to LONG amod CSV (year,word,count,term).")
    p.add_argument("--output-dir", required=True, help="Folder to write the final CSV into (created if missing).")
    p.add_argument("--target", required=True, help="Target label used only to name the output file.")

    p.add_argument("--top-n", type=int, default=20, help="Top-N per bin (default: 20).")
    p.add_argument("--stopwords-file", default="input/english.txt", help="Stopword list, one per line.")

    p.add_argument(
        "--year-bins",
        type=parse_year_bins,
        required=True,
        help='Comma-separated inclusive year ranges, e.g. "1985-1994,1995-2004,..."',
    )

    # Optional filters
    p.add_argument("--min-year", type=int, default=None, help="Only include rows with year >= this.")
    p.add_argument("--max-year", type=int, default=None, help="Only include rows with year <= this.")

    p.add_argument("--year-col", default="year")
    p.add_argument("--word-col", default="word")
    p.add_argument("--count-col", default="count")
    p.add_argument("--term-col", default="term")
    p.add_argument("--term-filter", default=None, help="Optional: keep only rows where term_col equals this.")

    # Match your cooccurrence filter: exclude hyphenated
    p.add_argument("--exclude-hyphens", action="store_true", help="Drop tokens containing '-'.")

    return p.parse_args()


def main():
    args = parse_args()

    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise SystemExit(f"ERROR: input CSV not found: {input_csv}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stop_words = load_stopwords(Path(args.stopwords_file))

    df = pd.read_csv(input_csv)

    for col in (args.year_col, args.word_col, args.count_col):
        if col not in df.columns:
            raise SystemExit(f"ERROR: Missing required column {col!r} in {input_csv.name}")

    if args.term_filter is not None:
        if args.term_col not in df.columns:
            raise SystemExit(f"ERROR: --term-filter provided but {args.term_col!r} column not found.")
        df = df[df[args.term_col].astype(str) == args.term_filter].copy()

    # types
    df[args.year_col] = pd.to_numeric(df[args.year_col], errors="coerce")
    df[args.count_col] = pd.to_numeric(df[args.count_col], errors="coerce")
    df = df.dropna(subset=[args.year_col, args.word_col, args.count_col]).copy()
    df[args.year_col] = df[args.year_col].astype(int)
    df[args.count_col] = df[args.count_col].astype(int)

    if args.min_year is not None:
        df = df[df[args.year_col] >= args.min_year]
    if args.max_year is not None:
        df = df[df[args.year_col] <= args.max_year]

    # normalize token
    df["_tok"] = df[args.word_col].astype(str).str.strip().str.lower()

    if args.exclude_hyphens:
        df = df[~df["_tok"].str.contains("-", na=False)]

    if stop_words:
        df = df[~df["_tok"].isin(stop_words)]

    # assign bins (skip not covered)
    df["_bin"] = df[args.year_col].apply(lambda y: year_to_bin_label(int(y), args.year_bins))
    df = df[df["_bin"].notna()].copy()

    if df.empty:
        raise SystemExit("ERROR: No rows left after filtering + binning. Check bins/filters/years.")

    # aggregate within bin (RAW SUM, matching cooccurrence script)
    agg = (
        df.groupby(["_bin", "_tok"], as_index=False)[args.count_col]
        .sum()
        .rename(columns={"_bin": "decade", "_tok": "cooccurrence", args.count_col: "count"})
    )

    rows = []
    for decade, g in agg.groupby("decade"):
        total = int(g["count"].sum())
        g = g.sort_values("count", ascending=False).head(args.top_n)
        for _, r in g.iterrows():
            cnt = int(r["count"])
            rows.append(
                {
                    "decade": decade,
                    "cooccurrence": r["cooccurrence"],
                    "count": cnt,
                    "total_cooccurrences_decade": total,
                    "normalized_count": round(cnt / total, 6) if total else 0,
                }
            )

    out = pd.DataFrame(rows)

    out_path = output_dir / f"{args.target}_top_cooccurrences_by_yearbins_nostopwords.csv"
    out.to_csv(out_path, index=False)
    print(f"✓ Saved: {out_path}")


if __name__ == "__main__":
    main()