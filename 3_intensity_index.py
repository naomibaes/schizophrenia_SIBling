#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute Intensifier Index (conditional probability)

I_y = P(Intensifier | Target mention in year y)
    = (# target mentions with an intensifying amod in y) / (# all target mentions in y)

Inputs
------
1) --amod-csv : CSV from 3_amod_pipeline.py with columns: [year, word, count, term]
2) --sent-csv : CSV of target-containing sentences (one row per sentence).
                Denominator is simply the per-year row count (after verifying the target occurs).

Output
------
<outdir>/intensifier_index_<target>.csv with columns:
[year, denom_total, num_intensified, intensifier_index]
"""

from __future__ import annotations
import argparse
import re
from pathlib import Path

import pandas as pd


# -------------------- CLI -------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute Intensifier Index per year.")
    p.add_argument("--target", required=True, help="Target head (e.g., schizophrenia)")
    p.add_argument("--amod-csv", required=True, help="Path to amod_<target>_year_count_*.csv")
    p.add_argument("--sent-csv", required=True, help="CSV with target-containing sentences (one row per sentence)")
    p.add_argument("--year-col", default="year", help="Year column name in sent-csv")
    p.add_argument("--text-col", default="raw_sent", help="Text column name in sent-csv")
    p.add_argument(
        "--intensifiers",
        default="great,intense,severe,harsh,major,extreme,powerful,serious,devastating,destructive,debilitating",
        help="Comma-separated list of intensifier adjective *lemmas*",
    )
    p.add_argument("--year-min", type=int, default=None, help="Optional min year (inclusive)")
    p.add_argument("--year-max", type=int, default=None, help="Optional max year (inclusive)")
    p.add_argument("--outdir", required=True, help="Directory for output CSV")
    return p.parse_args()


# -------------------- Main ------------------- #
def main() -> None:
    a = parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    TARGET = a.target.strip().lower()
    INTENS = {w.strip().lower() for w in a.intensifiers.split(",") if w.strip()}

    print(f"[info] target      : {TARGET}")
    print(f"[info] amod file   : {a.amod_csv}")
    print(f"[info] sentences   : {a.sent_csv}")
    print(f"[info] years       : {a.year_min}..{a.year_max}")
    print(f"[info] intensifiers: {sorted(INTENS)}")

    # ---------- Numerator: intensifier amods per year ----------
    amod = pd.read_csv(a.amod_csv)

    # sanity columns
    for col in ("year", "word", "count", "term"):
        if col not in amod.columns:
            raise KeyError(f"[fatal] Missing column in amod file: '{col}'")

    # filter by target + intensifiers
    num = (
        amod[(amod["term"].str.lower() == TARGET) & (amod["word"].str.lower().isin(INTENS))]
        .groupby("year", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "num_intensified"})
    )

    # ---------- Denominator: all target mentions per year ----------
    need_cols = {a.year_col, a.text_col}
    got_cols = set(pd.read_csv(a.sent_csv, nrows=0).columns)
    miss = need_cols - got_cols
    if miss:
        raise KeyError(f"[fatal] Missing columns in sentences file: {sorted(miss)}")

    sent = pd.read_csv(a.sent_csv, usecols=[a.year_col, a.text_col])

    # verify target actually present (in case file isn't perfectly filtered)
    pat = re.compile(rf"\b{re.escape(TARGET)}\b", flags=re.IGNORECASE)
    has_target = sent[a.text_col].astype(str).str.contains(pat, na=False)
    if (~has_target).any():
        n_bad = int((~has_target).sum())
        print(f"[warn] {n_bad} rows lacked the target; they will be excluded from the denominator.")
        sent = sent.loc[has_target]

    denom = (
        sent.groupby(a.year_col, as_index=False)
        .size()
        .rename(columns={a.year_col: "year", "size": "denom_total"})
    )

    # ---------- Optional year window ----------
    if a.year_min is not None:
        denom = denom[denom["year"] >= a.year_min]
        num = num[num["year"] >= a.year_min]
    if a.year_max is not None:
        denom = denom[denom["year"] <= a.year_max]
        num = num[num["year"] <= a.year_max]

    # ---------- Merge & compute conditional probability ----------
    out = denom.merge(num, on="year", how="left").fillna({"num_intensified": 0})
    out["intensifier_index"] = out["num_intensified"] / out["denom_total"]
    out = out.sort_values("year").astype({"year": int})

    outfile = outdir / f"intensifier_index_{TARGET}.csv"
    out.to_csv(outfile, index=False)
    print(f"[ok] wrote {outfile}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
