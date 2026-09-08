#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compute annual phrase proportions from a sentence corpus (numerator: phrase hits; denominator: total sentences per year)."
    )

    ap.add_argument("--corpus-name", required=True, help="Label to write into output (e.g., schizophrenic, schizophrenia).")

    ap.add_argument("--corpus-file", required=True, help="Cleaned sentence CSV/TSV.")
    ap.add_argument("--sep", default=",", help="Delimiter for corpus file (default: ','). Use '\\t' for TSV.")
    ap.add_argument("--encoding", default="utf-8", help="Encoding (default: utf-8).")

    ap.add_argument("--year-col", default="year", help="Year column name (default: year).")
    ap.add_argument("--text-col", default="raw_sent", help="Text column name (default: raw_sent).")

    ap.add_argument(
        "--phrase",
        action="append",
        required=True,
        help='Phrase to count (repeatable). Example: --phrase "person with schizophrenia"',
    )

    ap.add_argument("--case-sensitive", action="store_true", help="Case-sensitive matching (default: insensitive).")
    ap.add_argument(
        "--count-mode",
        choices=["row", "occ"],
        default="row",
        help="row = count rows/sentences containing phrase; occ = count total occurrences (default: row).",
    )

    ap.add_argument("--chunksize", type=int, default=100_000, help="Read in chunks (default: 100000).")

    ap.add_argument("--out", required=True, help="Output CSV path.")
    return ap.parse_args()


def phrase_to_regex(phrase: str) -> str:
    """
    Convert a literal phrase like "person with schizophrenia" into a regex that:
      - matches whole words
      - allows 1+ whitespace between tokens
    """
    tokens = phrase.strip().split()
    # \btoken\b \s+ \btoken\b ...
    parts = [rf"\b{re.escape(tok)}\b" for tok in tokens]
    return r"\s+".join(parts)


def main() -> None:
    args = parse_args()

    corpus_path = Path(args.corpus_file)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    year_col = args.year_col
    text_col = args.text_col

    flags = 0 if args.case_sensitive else re.IGNORECASE

    compiled: List[Tuple[str, str]] = []
    for ph in args.phrase:
        compiled.append((ph, phrase_to_regex(ph)))

    # Accumulators
    denom_by_year: Dict[int, int] = defaultdict(int)            # total sentences per year
    count_by_term_year: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))

    reader = pd.read_csv(
        corpus_path,
        sep=args.sep,
        encoding=args.encoding,
        usecols=[year_col, text_col],
        chunksize=args.chunksize,
        low_memory=False,
        engine="c",
    )

    for chunk in reader:
        chunk.columns = [c.strip() for c in chunk.columns]
        if year_col not in chunk.columns or text_col not in chunk.columns:
            raise KeyError(f"Missing required columns. Found: {list(chunk.columns)}")

        years = pd.to_numeric(chunk[year_col], errors="coerce").astype("Int64")
        texts = chunk[text_col].fillna("").astype(str)

        ok = years.notna()
        if not ok.any():
            continue

        years = years[ok].astype(int)
        texts = texts[ok]

        # Denominator: total rows per year
        vc = years.value_counts()
        for y, n in vc.items():
            denom_by_year[int(y)] += int(n)

        # Numerators
        for term, pat in compiled:
            if args.count_mode == "row":
                mask = texts.str.contains(pat, na=False, regex=True, flags=flags)
                if mask.any():
                    vc2 = years[mask].value_counts()
                    for y, n in vc2.items():
                        count_by_term_year[term][int(y)] += int(n)
            else:  # occ
                occ = texts.str.count(pat, flags=flags)
                tmp = pd.DataFrame({"year": years.values, "n": occ.values})
                gs = tmp.groupby("year", as_index=False)["n"].sum()
                for _, row in gs.iterrows():
                    count_by_term_year[term][int(row["year"])] += int(row["n"])

    # Build long output
    years_all = sorted(denom_by_year.keys())
    rows = []
    for term, _ in compiled:
        for y in years_all:
            denom = int(denom_by_year[y])
            cnt = int(count_by_term_year[term].get(y, 0))
            rows.append(
                {
                    "corpus": args.corpus_name,
                    "term": term,
                    "year": y,
                    "count": cnt,
                    "denom": denom,
                    "proportion": (cnt / denom) if denom else 0.0,
                }
            )

    df_out = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f"[OK] Saved -> {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        raise