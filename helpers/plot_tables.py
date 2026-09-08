#!/usr/bin/env python3
# robust_top_by_decade.py
# Build a rank x decade table of top-N words per decade from CSVs with flexible schemas.

import argparse
from pathlib import Path
import sys
from typing import Optional, List
import pandas as pd


# ---- helpers ----

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Return the first matching column (case-insensitive) from candidates, else None."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _require_col(df: pd.DataFrame, candidates: List[str], name_hint: str) -> str:
    col = _find_col(df, candidates)
    if not col:
        raise ValueError(f"Required column not found for {name_hint}. "
                         f"Tried: {', '.join(candidates)}. Available: {list(df.columns)}")
    return col


def _format_paren(value, decimals: int) -> str:
    if pd.isna(value):
        return ""
    try:
        x = float(value)
        return f"{x:.{decimals}f}"
    except Exception:
        return str(value)


def build_table(
    df: pd.DataFrame,
    top_n: int = 20,
    sort_by: Optional[str] = None,
    paren_col: Optional[str] = None,
    paren_decimals: int = 3
) -> pd.DataFrame:
    """
    Create rank (rows) x decade (columns) table of words. If rank is absent,
    compute per-decade ranks from `sort_by` (descending).
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    decade_col = _require_col(df, ["decade"], "decade")
    word_col   = _require_col(df, ["word", "cooccurrence", "token"], "word")
    count_col  = _find_col(df, ["count", "freq", "frequency"])
    norm_col   = _find_col(df, ["normalized_count", "norm_count", "rel_freq", "proportion"])
    rank_col   = _find_col(df, ["rank", "rnk"])

    if sort_by is None:
        if rank_col is not None:
            sort_mode = "rank"
            sort_col_resolved = rank_col
        elif norm_col is not None:
            sort_mode = "metric"
            sort_col_resolved = norm_col
        elif count_col is not None:
            sort_mode = "metric"
            sort_col_resolved = count_col
        else:
            raise ValueError("No rank/normalized/count found to sort by.")
    else:
        sc = _find_col(df, [sort_by])
        if not sc:
            raise ValueError(f"--sort-by column '{sort_by}' not found in columns: {list(df.columns)}")
        sort_mode = "metric" if sc != rank_col else "rank"
        sort_col_resolved = sc

    paren_col_resolved = None
    if paren_col:
        pr = _find_col(df, [paren_col])
        if not pr:
            raise ValueError(f"--paren-col '{paren_col}' not found in columns: {list(df.columns)}")
        paren_col_resolved = pr
    else:
        paren_col_resolved = norm_col or count_col

    for col in [count_col, norm_col, sort_col_resolved, paren_col_resolved]:
        if col and df[col].dtype == "object":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if sort_mode == "rank":
        df = df.dropna(subset=[rank_col])
        df = df[df[rank_col] >= 1]
        df[rank_col] = df[rank_col].astype(int)
        sub = (
            df.sort_values([decade_col, rank_col], ascending=[True, True])
              .groupby(decade_col, group_keys=False)
              .head(top_n)
              .copy()
        )
        sub["__rank__"] = sub[rank_col]
    else:
        if df[sort_col_resolved].isna().all():
            raise ValueError(f"All values in sort-by column '{sort_col_resolved}' are NaN.")
        sub = (
            df.sort_values([decade_col, sort_col_resolved], ascending=[True, False])
              .groupby(decade_col, group_keys=False)
              .head(top_n)
              .copy()
        )
        sub["__rank__"] = (
            sub.groupby(decade_col)[sort_col_resolved]
               .rank(method="first", ascending=False)
               .astype(int)
        )

    if paren_col_resolved:
        sub["__display__"] = sub.apply(
            lambda r: f"{r[word_col]} ({_format_paren(r[paren_col_resolved], paren_decimals)})",
            axis=1
        )
    else:
        sub["__display__"] = sub[word_col].astype(str)

    table = sub.pivot_table(index="__rank__", columns=decade_col, values="__display__", aggfunc="first")

    table.index.name = "rank"
    table = table.reindex(range(1, top_n + 1))
    try:
        sorted_cols = sorted(table.columns, key=lambda x: int(str(x)))
    except Exception:
        sorted_cols = sorted(table.columns, key=lambda x: str(x))
    table = table.reindex(sorted_cols, axis=1)

    return table.fillna("")


def process_file(
    path: Path,
    term: Optional[str],
    top_n: int,
    out_dir: Optional[Path],
    sort_by: Optional[str],
    paren_col: Optional[str],
    paren_decimals: int
) -> None:
    df = pd.read_csv(path)
    if term:
        term_col = _find_col(df, ["term"])
        if term_col:
            df = df[df[term_col].astype(str) == term]

    table = build_table(df, top_n, sort_by, paren_col, paren_decimals)

    print(f"\n### Top {top_n} by decade — {path.name}" + (f" [term={term}]" if term else ""))
    print(table.to_markdown(tablefmt="github"))

    if out_dir is None:
        out_dir = path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix_bits = [f"top{top_n}_by_decade"]
    if sort_by:
        suffix_bits.append(f"sorted_{sort_by}")
    stem = path.stem + (f".{term}" if term else "") + "." + ".".join(suffix_bits)

    # Save Markdown only
    (out_dir / f"{stem}.md").write_text(
        table.to_markdown(tablefmt="github"), encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser(description="Create a rank x decade table of top-N words from flexible CSV schemas.")
    p.add_argument("--input", type=str, required=True, help="CSV file or a directory of CSVs.")
    p.add_argument("--term", type=str, default=None, help="Optional term filter (uses 'term' column if present).")
    p.add_argument("--top-n", type=int, default=20, help="Number of ranks to include.")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory (default: alongside input).")
    p.add_argument("--sort-by", type=str, default=None, help="Column to sort by when rank is absent.")
    p.add_argument("--paren-col", type=str, default=None, help="Column to show in parentheses.")
    p.add_argument("--paren-decimals", type=int, default=3, help="Decimal places for parentheses value.")
    args = p.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir) if args.out_dir else None

    if in_path.is_dir():
        csvs = sorted(in_path.glob("*.csv"))
        if not csvs:
            print(f"No CSV files found in {in_path}", file=sys.stderr)
            sys.exit(1)
        for csv in csvs:
            process_file(csv, args.term, args.top_n, out_dir, args.sort_by, args.paren_col, args.paren_decimals)
    else:
        if not in_path.exists():
            print(f"Input file not found: {in_path}", file=sys.stderr)
            sys.exit(1)
        process_file(in_path, args.term, args.top_n, out_dir, args.sort_by, args.paren_col, args.paren_decimals)


if __name__ == "__main__":
    main()
