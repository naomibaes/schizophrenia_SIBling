#!/usr/bin/env python3
"""
Compute anchored time-bin distinctive words for two target terms using
weighted log-odds with an empirical Bayes / Dirichlet prior
("fightin' words"; Monroe et al., 2008).

Designed for input folders containing yearly co-occurrence CSVs like:
    schizophrenia_1985_cooccurrences.csv
    schizophrenic_1985_cooccurrences.csv

Each CSV should have:
    cooccurrence,count

This version:
1. bins years relative to the user-supplied --start-year
2. respects the user-supplied --end-year
3. writes one master export file with top words across all bins

Example usage:
python 3_log_odds_distinctive_words.py \
    --dir-a output/cooccurrences_by_year/schizophrenia \
    --dir-b output/cooccurrences_by_year/schizophrenic \
    --label-a schizophrenia \
    --label-b schizophrenic \
    --start-year 1985 \
    --end-year 2025 \
    --decade-size 10 \
    --min-count 5 \
    --top-k 20 \
    --output-dir output/log_odds_distinctive_words
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


YEAR_PATTERN = re.compile(r"_(\d{4})_cooccurrences\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute weighted log-odds distinctive words in anchored time bins."
    )
    parser.add_argument("--dir-a", required=True, help="Folder with yearly co-occurrence CSVs for group A.")
    parser.add_argument("--dir-b", required=True, help="Folder with yearly co-occurrence CSVs for group B.")
    parser.add_argument("--label-a", default="schizophrenia", help="Name for group A.")
    parser.add_argument("--label-b", default="schizophrenic", help="Name for group B.")
    parser.add_argument("--start-year", type=int, required=True, help="First year to include.")
    parser.add_argument("--end-year", type=int, required=True, help="Last year to include.")
    parser.add_argument("--decade-size", type=int, default=10, help="Bin width; usually 10.")
    parser.add_argument(
        "--prior-scope",
        choices=["within_decade", "global"],
        default="within_decade",
        help=(
            "Use pooled counts from each bin as prior ('within_decade') or pooled counts "
            "across the full period ('global')."
        ),
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=5,
        help="Minimum pooled token count in A+B within a bin for a word to be retained.",
    )
    parser.add_argument(
        "--min-doc-years",
        type=int,
        default=1,
        help="Minimum number of distinct years within the bin in which the word appears across A+B.",
    )
    parser.add_argument(
        "--exclude-terms",
        nargs="*",
        default=[],
        help="Optional lemmas to exclude explicitly (e.g. target words or artifacts).",
    )
    parser.add_argument(
        "--alpha-scale",
        type=float,
        default=1.0,
        help=(
            "Scale factor for the Dirichlet prior. 1.0 uses pooled counts directly. "
            "Lower values shrink less; higher values shrink more."
        ),
    )
    parser.add_argument("--top-k", type=int, default=20, help="Number of top distinctive words to save per side.")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    return parser.parse_args()


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {path}\n{e}") from e

    expected = {"cooccurrence", "count"}
    if not expected.issubset(df.columns):
        raise ValueError(
            f"{path} must contain columns {expected}, but has {list(df.columns)}"
        )
    return df


def extract_year(path: Path) -> Optional[int]:
    m = YEAR_PATTERN.search(path.name)
    if m:
        return int(m.group(1))
    return None


def anchored_bin_label(year: int, start_year: int, end_year: int, bin_size: int = 10) -> str:
    """
    Anchor bins to the provided start_year.

    Example:
    start_year=1985, end_year=2025, bin_size=10
      1985 -> 1985-1994
      1994 -> 1985-1994
      1995 -> 1995-2004
      ...
      2025 -> 2025-2025
    """
    if year < start_year or year > end_year:
        raise ValueError(f"Year {year} outside requested range [{start_year}, {end_year}]")

    offset = year - start_year
    bin_start = start_year + (offset // bin_size) * bin_size
    bin_end = min(bin_start + bin_size - 1, end_year)
    return f"{bin_start}-{bin_end}"


def load_yearly_counts(
    folder: Path,
    start_year: int,
    end_year: int,
    exclude_terms: set[str],
) -> Dict[int, Counter]:
    """
    Load yearly co-occurrence counts from one folder into:
        {year: Counter({word: count, ...}), ...}
    """
    yearly = {}

    files = sorted(folder.glob("*_cooccurrences.csv"))
    if not files:
        raise FileNotFoundError(f"No *_cooccurrences.csv files found in {folder}")

    for fp in files:
        year = extract_year(fp)
        if year is None:
            continue
        if year < start_year or year > end_year:
            continue

        df = safe_read_csv(fp)
        df["cooccurrence"] = df["cooccurrence"].astype(str).str.strip().str.lower()
        df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)

        df = df[(df["count"] > 0) & (df["cooccurrence"] != "")]
        if exclude_terms:
            df = df[~df["cooccurrence"].isin(exclude_terms)]

        counts = Counter(dict(zip(df["cooccurrence"], df["count"])))
        yearly[year] = counts

    if not yearly:
        raise ValueError(
            f"No valid yearly files loaded from {folder} after year filtering."
        )

    return yearly


def aggregate_to_bins(
    yearly_counts: Dict[int, Counter],
    start_year: int,
    end_year: int,
    bin_size: int,
) -> Dict[str, Counter]:
    binned = defaultdict(Counter)
    for year, counter in yearly_counts.items():
        bin_name = anchored_bin_label(year, start_year, end_year, bin_size)
        binned[bin_name].update(counter)
    return dict(binned)


def aggregate_year_presence(
    yearly_counts: Dict[int, Counter],
    start_year: int,
    end_year: int,
    bin_size: int,
) -> Dict[str, Counter]:
    """
    For each bin, count in how many distinct years each word appears.
    """
    binned_presence = defaultdict(Counter)
    for year, counter in yearly_counts.items():
        bin_name = anchored_bin_label(year, start_year, end_year, bin_size)
        for word, count in counter.items():
            if count > 0:
                binned_presence[bin_name][word] += 1
    return dict(binned_presence)


def build_global_prior(
    bin_counts_a: Dict[str, Counter],
    bin_counts_b: Dict[str, Counter],
) -> Counter:
    prior = Counter()
    for c in bin_counts_a.values():
        prior.update(c)
    for c in bin_counts_b.values():
        prior.update(c)
    return prior


def weighted_log_odds(
    counts_a: Counter,
    counts_b: Counter,
    alpha_prior: Counter,
    alpha_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Compute weighted log-odds with Dirichlet prior for all words in the union vocab.

    Returns a dataframe with:
        word, count_a, count_b, alpha_w, delta, var, z
    """
    vocab = sorted(set(counts_a) | set(counts_b) | set(alpha_prior))
    if not vocab:
        return pd.DataFrame(
            columns=["word", "count_a", "count_b", "alpha_w", "delta", "var", "z"]
        )

    alpha0 = float(sum(alpha_prior.values())) * alpha_scale
    if alpha0 <= 0:
        raise ValueError("Prior mass must be > 0.")

    n_a = float(sum(counts_a.values()))
    n_b = float(sum(counts_b.values()))

    rows = []
    for w in vocab:
        y_a = float(counts_a.get(w, 0))
        y_b = float(counts_b.get(w, 0))
        alpha_w = float(alpha_prior.get(w, 0)) * alpha_scale

        if alpha_w <= 0:
            continue

        denom_a = n_a + alpha0 - y_a - alpha_w
        denom_b = n_b + alpha0 - y_b - alpha_w

        if denom_a <= 0 or denom_b <= 0:
            continue

        delta = math.log((y_a + alpha_w) / denom_a) - math.log((y_b + alpha_w) / denom_b)
        var = (1.0 / (y_a + alpha_w)) + (1.0 / (y_b + alpha_w))
        z = delta / math.sqrt(var)

        rows.append(
            {
                "word": w,
                "count_a": int(y_a),
                "count_b": int(y_b),
                "alpha_w": alpha_w,
                "delta": delta,
                "var": var,
                "z": z,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("z", ascending=False).reset_index(drop=True)
    return df


def ordered_bin_labels(start_year: int, end_year: int, bin_size: int) -> list[str]:
    """
    Create all anchored bin labels in chronological order, including final partial bin.
    """
    labels = []
    current = start_year
    while current <= end_year:
        bin_end = min(current + bin_size - 1, end_year)
        labels.append(f"{current}-{bin_end}")
        current += bin_size
    return labels


def main() -> None:
    args = parse_args()

    if args.end_year < args.start_year:
        raise ValueError("--end-year must be >= --start-year")
    if args.decade_size <= 0:
        raise ValueError("--decade-size must be > 0")

    dir_a = Path(args.dir_a)
    dir_b = Path(args.dir_b)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    exclude_terms = {x.strip().lower() for x in args.exclude_terms}
    exclude_terms.update({args.label_a.lower(), args.label_b.lower()})

    print("Loading yearly co-occurrence counts...")
    yearly_a = load_yearly_counts(
        folder=dir_a,
        start_year=args.start_year,
        end_year=args.end_year,
        exclude_terms=exclude_terms,
    )
    yearly_b = load_yearly_counts(
        folder=dir_b,
        start_year=args.start_year,
        end_year=args.end_year,
        exclude_terms=exclude_terms,
    )

    print(f"Loaded {len(yearly_a)} yearly files for A ({args.label_a})")
    print(f"Loaded {len(yearly_b)} yearly files for B ({args.label_b})")

    print("Aggregating to anchored bins...")
    bin_counts_a = aggregate_to_bins(yearly_a, args.start_year, args.end_year, args.decade_size)
    bin_counts_b = aggregate_to_bins(yearly_b, args.start_year, args.end_year, args.decade_size)
    bin_presence_a = aggregate_year_presence(yearly_a, args.start_year, args.end_year, args.decade_size)
    bin_presence_b = aggregate_year_presence(yearly_b, args.start_year, args.end_year, args.decade_size)

    all_bins = ordered_bin_labels(args.start_year, args.end_year, args.decade_size)
    global_prior = build_global_prior(bin_counts_a, bin_counts_b)

    summary_rows = []
    master_rows = []

    for bin_name in all_bins:
        counts_a = bin_counts_a.get(bin_name, Counter())
        counts_b = bin_counts_b.get(bin_name, Counter())

        if sum(counts_a.values()) == 0 and sum(counts_b.values()) == 0:
            print(f"Skipping {bin_name}: no tokens on either side.")
            continue
        if sum(counts_a.values()) == 0 or sum(counts_b.values()) == 0:
            print(f"Skipping {bin_name}: one side has zero tokens.")
            continue

        if args.prior_scope == "within_decade":
            alpha_prior = counts_a + counts_b
        else:
            alpha_prior = global_prior

        df = weighted_log_odds(
            counts_a=counts_a,
            counts_b=counts_b,
            alpha_prior=alpha_prior,
            alpha_scale=args.alpha_scale,
        )

        if df.empty:
            print(f"Skipping {bin_name}: no words after log-odds computation.")
            continue

        pooled = pd.Series(counts_a, dtype="int64").add(
            pd.Series(counts_b, dtype="int64"), fill_value=0
        ).astype(int)

        pres_a = pd.Series(bin_presence_a.get(bin_name, Counter()), dtype="int64")
        pres_b = pd.Series(bin_presence_b.get(bin_name, Counter()), dtype="int64")
        pooled_presence = pres_a.add(pres_b, fill_value=0).astype(int)

        df["pooled_count"] = df["word"].map(pooled).fillna(0).astype(int)
        df["year_presence"] = df["word"].map(pooled_presence).fillna(0).astype(int)

        df = df[df["pooled_count"] >= args.min_count]
        df = df[df["year_presence"] >= args.min_doc_years]

        if df.empty:
            print(f"Skipping {bin_name}: no words survive filters.")
            continue

        df = df.sort_values("z", ascending=False).reset_index(drop=True)

        # Save full per-bin table
        full_fp = outdir / f"{bin_name}_weighted_log_odds_full.csv"
        df.to_csv(full_fp, index=False)

        # Top distinctive for A
        top_a = df.head(args.top_k).copy()
        top_a["distinctive_for"] = args.label_a
        top_a["bin"] = bin_name
        top_a["rank"] = range(1, len(top_a) + 1)
        top_a_fp = outdir / f"{bin_name}_top_{args.label_a}.csv"
        top_a.to_csv(top_a_fp, index=False)

        # Top distinctive for B
        top_b = df.sort_values("z", ascending=True).head(args.top_k).copy()
        top_b["distinctive_for"] = args.label_b
        top_b["bin"] = bin_name
        top_b["rank"] = range(1, len(top_b) + 1)
        top_b_fp = outdir / f"{bin_name}_top_{args.label_b}.csv"
        top_b.to_csv(top_b_fp, index=False)

        # Add to master export
        master_rows.append(
            top_a[
                [
                    "bin",
                    "distinctive_for",
                    "rank",
                    "word",
                    "count_a",
                    "count_b",
                    "pooled_count",
                    "year_presence",
                    "alpha_w",
                    "delta",
                    "var",
                    "z",
                ]
            ].copy()
        )
        master_rows.append(
            top_b[
                [
                    "bin",
                    "distinctive_for",
                    "rank",
                    "word",
                    "count_a",
                    "count_b",
                    "pooled_count",
                    "year_presence",
                    "alpha_w",
                    "delta",
                    "var",
                    "z",
                ]
            ].copy()
        )

        summary_rows.append(
            {
                "bin": bin_name,
                "tokens_a": int(sum(counts_a.values())),
                "tokens_b": int(sum(counts_b.values())),
                "vocab_a": int(len(counts_a)),
                "vocab_b": int(len(counts_b)),
                "shared_vocab": int(len(set(counts_a) & set(counts_b))),
                "n_words_after_filter": int(len(df)),
                "top_word_a": top_a.iloc[0]["word"] if not top_a.empty else None,
                "top_z_a": float(top_a.iloc[0]["z"]) if not top_a.empty else None,
                "top_word_b": top_b.iloc[0]["word"] if not top_b.empty else None,
                "top_z_b": float(top_b.iloc[0]["z"]) if not top_b.empty else None,
            }
        )

        print(f"\n=== {bin_name} ===")
        print(f"Saved: {full_fp}")
        print(f"Top distinctive for {args.label_a}:")
        print(top_a[["word", "count_a", "count_b", "pooled_count", "year_presence", "z"]].to_string(index=False))

        print(f"\nTop distinctive for {args.label_b}:")
        print(top_b[["word", "count_a", "count_b", "pooled_count", "year_presence", "z"]].to_string(index=False))

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values("bin")
        summary_fp = outdir / "summary.csv"
        summary_df.to_csv(summary_fp, index=False)
        print(f"\nSaved summary: {summary_fp}")
    else:
        print("\nNo summary outputs were generated.")

    if master_rows:
        master_df = pd.concat(master_rows, ignore_index=True)

        # Optional tidy ordering
        master_df["bin_order_start"] = master_df["bin"].str.split("-").str[0].astype(int)
        master_df = master_df.sort_values(
            by=["bin_order_start", "distinctive_for", "rank"],
            ascending=[True, True, True]
        ).drop(columns=["bin_order_start"])

        master_fp = outdir / "top_distinctive_words_master.csv"
        master_df.to_csv(master_fp, index=False)
        print(f"Saved master export: {master_fp}")
    else:
        print("No master export was generated.")


if __name__ == "__main__":
    main()