#!/usr/bin/env python3
# Compute annual relative frequency = (# target articles per year) / (# total articles per year)

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import pandas as pd
from typing import List

def parse_args():
    ap = argparse.ArgumentParser(description="Annual article relative frequency for a target term")
    ap.add_argument("--target", required=True,
                    help="Target label used in filenames; spaces become underscores.")
    # You can pass an explicit file (bypasses templates) ...
    ap.add_argument("--target-file", default=None,
                    help="Explicit path to target counts CSV (overrides templates).")
    # ... or use a templated DIR + FILE
    ap.add_argument("--target-dir-tmpl",
                    default="0_corpus_processing/output/descriptives",
                    help="Template for the directory containing target CSV; may include {target}, "
                         "e.g. '.../descriptives_{target}'.")
    ap.add_argument("--target-file-tmpl",
                    default="{target}_text_counts_byyear.csv",
                    help="Filename template inside the target dir; may include {target}.")
    # Totals
    ap.add_argument("--total-file",
                    default="/home/ec2-user/SageMaker/data/usnewsstream_article_counts_byyear.csv",
                    help="CSV with total article counts per year.")
    # Output
    ap.add_argument("--out",
                    default="output/rel_freq_text_counts_byyear_{target}.csv",
                    help="Output CSV path template (may include {target}).")
    # Optional column names (defaults assume 'year' and 'count')
    ap.add_argument("--target-year-col", default="year")
    ap.add_argument("--target-count-col", default="count")
    ap.add_argument("--total-year-col", default="year")
    ap.add_argument("--total-count-col", default="count")
    # Thousands separators
    ap.add_argument("--target-thousands", default=None)
    ap.add_argument("--total-thousands", default=",")
    return ap.parse_args()

def _glob_candidates(parent: Path, target_slug: str) -> List[Path]:
    """Try a few common patterns within the given parent directory."""
    pats = [
        f"*{target_slug}*text_counts*byyear*.csv",
        f"*{target_slug}*sentence_count*by_year*.csv",
        f"text_counts_byyear*.csv",
        f"*{target_slug}*byyear*.csv",
    ]
    out: List[Path] = []
    for pat in pats:
        out.extend(sorted(parent.glob(pat)))
    return out

def resolve_target_file(args, target_slug: str) -> Path:
    if args.target_file:
        p = Path(args.target_file)
        if not p.exists():
            raise FileNotFoundError(f"--target-file not found: {p}")
        return p

    target_dir = Path(args.target_dir_tmpl.format(target=target_slug))
    candidate = target_dir / args.target_file_tmpl.format(target=target_slug)
    if candidate.exists():
        return candidate

    # Fallback: glob for likely names within the resolved directory
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")

    cands = _glob_candidates(target_dir, target_slug)
    if cands:
        print(f"[Info] Using auto-detected target file: {cands[0]}")
        return cands[0]

    # Helpful listing
    listing = "\n".join(x.name for x in sorted(target_dir.glob('*.csv'))[:25])
    raise FileNotFoundError(
        f"Could not find target file.\n"
        f"  Tried: {candidate}\n"
        f"  Looked in: {target_dir}\n"
        f"  First CSVs there:\n{listing}"
    )

def main():
    args = parse_args()
    target_slug = args.target.strip().lower().replace(" ", "_")

    target_file = resolve_target_file(args, target_slug)
    total_file  = Path(args.total_file)
    out_path    = Path(args.out.format(target=target_slug))

    # --- Load ---
    df_target = pd.read_csv(target_file, thousands=args.target_thousands)
    df_total  = pd.read_csv(total_file, thousands=args.total_thousands)

    # --- Normalize column names ---
    t_year, t_cnt = args.target_year_col, args.target_count_col
    g_year, g_cnt = args.total_year_col, args.total_count_col
    for col, df, label in [
        (t_year, df_target, "target-year-col"),
        (t_cnt,  df_target, "target-count-col"),
        (g_year, df_total,  "total-year-col"),
        (g_cnt,  df_total,  "total-count-col"),
    ]:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not in {'target' if 'target' in label else 'total'} CSV. "
                           f"Use --{label} to set it.")

    df_target = df_target[[t_year, t_cnt]].rename(columns={t_year: "year", t_cnt: "count_target"})
    df_total  = df_total[[g_year, g_cnt]].rename(columns={g_year: "year", g_cnt: "count_total"})

    # --- Merge + compute proportion ---
    df = pd.merge(df_total, df_target, on="year", how="left")
    df["count_target"] = df["count_target"].fillna(0)
    df["proportion"] = df["count_target"] / df["count_total"]

    # --- Save ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved proportion file → {out_path}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        raise
