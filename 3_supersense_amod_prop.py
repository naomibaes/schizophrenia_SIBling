#!/usr/bin/env python3
"""
Map adjective modifiers of schizophrenia / schizophrenic to adjective supersenses
using Tsvetkov et al.'s released words.predicted resource.

Inputs
------
1) output/amod_cooccurrences_by_year/
      amod_schizophrenia_year_count_usnews.csv
      amod_schizophrenic_year_count_usnews.csv

   Expected columns:
      year,word,count,term

2) ../resources/words.predicted

Outputs
-------
Creates:
  output/adjective_supersenses/

Files:
  adjective_supersense_year_counts_hard.csv
  adjective_supersense_year_props_hard.csv
  adjective_supersense_decade_counts_hard.csv
  adjective_supersense_decade_props_hard.csv

  adjective_supersense_year_counts_soft.csv
  adjective_supersense_year_props_soft.csv
  adjective_supersense_decade_counts_soft.csv
  adjective_supersense_decade_props_soft.csv

  adjective_supersense_lookup_parsed.csv
  adjective_supersense_coverage_by_term.csv
  adjective_supersense_coverage_by_term_year.csv
  adjective_supersense_unmapped_adjectives.csv

  adjective_supersense_top_words_global_hard.csv
  adjective_supersense_top_words_decade_hard.csv
  adjective_supersense_top_words_global_soft.csv
  adjective_supersense_top_words_decade_soft.csv

Notes
-----
- HARD version: each adjective lemma gets its top predicted supersense.
- SOFT version: each adjective contributes fractional counts according to the
  posterior distribution in words.predicted.
- Decades are simple floor bins: 1980 -> 1980s, 1994 -> 1990s, etc.
- Top-word outputs let you inspect which adjectives most strongly populate each
  supersense overall and within each decade.
"""

import ast
import re
from pathlib import Path

import pandas as pd


# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
INPUT_DIR = Path("output/amod_cooccurrences_by_year")
WORDS_PREDICTED_PATH = Path("../resources/words.predicted")
OUTPUT_DIR = Path("output/adjective_supersenses")

SCHIZOPHRENIA_FILE = INPUT_DIR / "amod_schizophrenia_year_count_usnews.csv"
SCHIZOPHRENIC_FILE = INPUT_DIR / "amod_schizophrenic_year_count_usnews.csv"

TOP_N = 20


# -------------------------------------------------------------------
# Supersense labels expected in the resource
# -------------------------------------------------------------------
SUPER_SENSES = [
    "BEHAVIOR",
    "BODY",
    "FEELING",
    "MIND",
    "MISCELLANEOUS",
    "MOTION",
    "PERCEPTION",
    "QUANTITY",
    "SOCIAL",
    "SPATIAL",
    "SUBSTANCE",
    "TEMPORAL",
    "WEATHER",
]


# -------------------------------------------------------------------
# Utilities
# -------------------------------------------------------------------
def clean_adj(word: str) -> str:
    """Normalize adjective form for joining."""
    return str(word).strip().lower()


def year_to_decade_label(year: int) -> str:
    return f"{(int(year) // 10) * 10}s"


def parse_words_predicted_line(line: str):
    """
    Parse one line from words.predicted.

    Expected rough format:
      abandoned  FEELING {"BEHAVIOR": 0.068, ...}

    Returns:
      lemma, top_label, posterior_dict
    """
    line = line.strip()
    if not line:
        return None

    m = re.match(r"^(\S+)\s+([A-Z]+)\s+(\{.*\})$", line)
    if not m:
        return None

    lemma = clean_adj(m.group(1))
    top_label = m.group(2).strip().upper()
    dict_str = m.group(3).strip()

    try:
        posterior = ast.literal_eval(dict_str)
    except Exception:
        return None

    if not isinstance(posterior, dict):
        return None

    posterior_clean = {}
    total = 0.0
    for k, v in posterior.items():
        try:
            k2 = str(k).strip().upper()
            v2 = float(v)
            posterior_clean[k2] = v2
            total += v2
        except Exception:
            continue

    if total > 0:
        posterior_clean = {k: v / total for k, v in posterior_clean.items()}

    return lemma, top_label, posterior_clean


def load_words_predicted(path: Path) -> pd.DataFrame:
    """
    Parse words.predicted into a dataframe:
      lemma, top_supersense, plus one column per supersense posterior.
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_words_predicted_line(line)
            if parsed is None:
                continue

            lemma, top_label, posterior = parsed
            row = {
                "lemma": lemma,
                "top_supersense": top_label,
            }
            for ss in SUPER_SENSES:
                row[f"p_{ss}"] = posterior.get(ss, 0.0)
            rows.append(row)

    if not rows:
        raise ValueError(f"No usable rows parsed from {path}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["lemma"]).reset_index(drop=True)
    return df


def load_amod_file(path: Path) -> pd.DataFrame:
    """
    Load amod year counts.
    Required columns: year, word, count, term
    """
    df = pd.read_csv(path)

    required = {"year", "word", "count", "term"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")

    df = df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(float)
    df["term"] = df["term"].astype(str).str.strip().str.lower()
    df["word"] = df["word"].astype(str).str.strip()
    df["lemma"] = df["word"].map(clean_adj)
    df["decade"] = df["year"].map(year_to_decade_label)

    df = df.dropna(subset=["year"])
    df = df[df["count"] > 0].reset_index(drop=True)
    return df


# -------------------------------------------------------------------
# Core aggregation outputs
# -------------------------------------------------------------------
def make_hard_outputs(amod_df: pd.DataFrame, lookup_df: pd.DataFrame):
    """
    HARD assignment:
      each adjective token goes entirely to its top predicted supersense.
    """
    merged = amod_df.merge(lookup_df, on="lemma", how="left")
    mapped = merged[merged["top_supersense"].notna()].copy()
    mapped = mapped.rename(columns={"top_supersense": "supersense"})

    year_counts = (
        mapped.groupby(["term", "year", "supersense"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "token_count"})
    )

    year_totals = (
        year_counts.groupby(["term", "year"], as_index=False)["token_count"]
        .sum()
        .rename(columns={"token_count": "term_year_total_tokens"})
    )

    year_props = year_counts.merge(year_totals, on=["term", "year"], how="left")
    year_props["prop"] = year_props["token_count"] / year_props["term_year_total_tokens"]

    decade_counts = (
        mapped.groupby(["term", "decade", "supersense"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "token_count"})
    )

    decade_totals = (
        decade_counts.groupby(["term", "decade"], as_index=False)["token_count"]
        .sum()
        .rename(columns={"token_count": "term_decade_total_tokens"})
    )

    decade_props = decade_counts.merge(decade_totals, on=["term", "decade"], how="left")
    decade_props["prop"] = decade_props["token_count"] / decade_props["term_decade_total_tokens"]

    return mapped, year_counts, year_props, decade_counts, decade_props


def make_soft_outputs(amod_df: pd.DataFrame, lookup_df: pd.DataFrame):
    """
    SOFT assignment:
      each adjective token contributes fractionally across supersenses
      according to its posterior probabilities.
    """
    merged = amod_df.merge(lookup_df, on="lemma", how="left")
    mapped = merged[merged["top_supersense"].notna()].copy()

    soft_rows = []
    for _, row in mapped.iterrows():
        term = row["term"]
        year = int(row["year"])
        decade = row["decade"]
        word = row["word"]
        lemma = row["lemma"]
        count = float(row["count"])

        for ss in SUPER_SENSES:
            p = row.get(f"p_{ss}", 0.0)
            if pd.isna(p) or p <= 0:
                continue

            soft_rows.append(
                {
                    "term": term,
                    "year": year,
                    "decade": decade,
                    "word": word,
                    "lemma": lemma,
                    "supersense": ss,
                    "posterior": float(p),
                    "weighted_token_count": count * float(p),
                }
            )

    soft_df = pd.DataFrame(soft_rows)
    if soft_df.empty:
        raise ValueError("Soft supersense expansion produced no rows.")

    year_counts = (
        soft_df.groupby(["term", "year", "supersense"], as_index=False)["weighted_token_count"]
        .sum()
    )

    year_totals = (
        year_counts.groupby(["term", "year"], as_index=False)["weighted_token_count"]
        .sum()
        .rename(columns={"weighted_token_count": "term_year_total_tokens"})
    )

    year_props = year_counts.merge(year_totals, on=["term", "year"], how="left")
    year_props["prop"] = year_props["weighted_token_count"] / year_props["term_year_total_tokens"]

    decade_counts = (
        soft_df.groupby(["term", "decade", "supersense"], as_index=False)["weighted_token_count"]
        .sum()
    )

    decade_totals = (
        decade_counts.groupby(["term", "decade"], as_index=False)["weighted_token_count"]
        .sum()
        .rename(columns={"weighted_token_count": "term_decade_total_tokens"})
    )

    decade_props = decade_counts.merge(decade_totals, on=["term", "decade"], how="left")
    decade_props["prop"] = decade_props["weighted_token_count"] / decade_props["term_decade_total_tokens"]

    return soft_df, year_counts, year_props, decade_counts, decade_props


# -------------------------------------------------------------------
# Coverage outputs
# -------------------------------------------------------------------
def make_coverage_outputs(amod_df: pd.DataFrame, lookup_df: pd.DataFrame):
    merged = amod_df.merge(lookup_df[["lemma", "top_supersense"]], on="lemma", how="left")
    merged["is_mapped"] = merged["top_supersense"].notna()

    coverage_term = (
        merged.groupby("term", as_index=False)
        .agg(
            total_tokens=("count", "sum"),
            mapped_tokens=("count", lambda s: s[merged.loc[s.index, "is_mapped"]].sum()),
            unique_adjectives=("lemma", "nunique"),
            unique_mapped=("lemma", lambda s: s[merged.loc[s.index, "is_mapped"]].nunique()),
        )
    )
    coverage_term["mapped_token_pct"] = coverage_term["mapped_tokens"] / coverage_term["total_tokens"]
    coverage_term["mapped_unique_pct"] = coverage_term["unique_mapped"] / coverage_term["unique_adjectives"]

    coverage_term_year = (
        merged.groupby(["term", "year"], as_index=False)
        .agg(
            total_tokens=("count", "sum"),
            mapped_tokens=("count", lambda s: s[merged.loc[s.index, "is_mapped"]].sum()),
            unique_adjectives=("lemma", "nunique"),
            unique_mapped=("lemma", lambda s: s[merged.loc[s.index, "is_mapped"]].nunique()),
        )
    )
    coverage_term_year["mapped_token_pct"] = coverage_term_year["mapped_tokens"] / coverage_term_year["total_tokens"]
    coverage_term_year["mapped_unique_pct"] = coverage_term_year["unique_mapped"] / coverage_term_year["unique_adjectives"]

    unmapped = (
        merged[~merged["is_mapped"]]
        .groupby(["term", "lemma"], as_index=False)
        .agg(
            total_count=("count", "sum"),
            first_year=("year", "min"),
            last_year=("year", "max"),
        )
        .sort_values(["term", "total_count"], ascending=[True, False])
    )

    return coverage_term, coverage_term_year, unmapped


# -------------------------------------------------------------------
# Top-word outputs
# -------------------------------------------------------------------
def make_top_words_global_hard(mapped_hard: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """
    Top lemmas contributing to each supersense globally (hard assignment).
    """
    out = (
        mapped_hard.groupby(["term", "supersense", "lemma"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "total_count"})
    )

    totals = (
        out.groupby(["term", "supersense"], as_index=False)["total_count"]
        .sum()
        .rename(columns={"total_count": "supersense_total_count"})
    )

    out = out.merge(totals, on=["term", "supersense"], how="left")
    out["share_within_supersense"] = out["total_count"] / out["supersense_total_count"]
    out = out.sort_values(
        ["term", "supersense", "total_count", "lemma"],
        ascending=[True, True, False, True]
    )
    out["rank"] = out.groupby(["term", "supersense"]).cumcount() + 1
    out = out[out["rank"] <= top_n].reset_index(drop=True)
    return out


def make_top_words_decade_hard(mapped_hard: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """
    Top lemmas contributing to each supersense by decade (hard assignment).
    """
    out = (
        mapped_hard.groupby(["term", "decade", "supersense", "lemma"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "total_count"})
    )

    totals = (
        out.groupby(["term", "decade", "supersense"], as_index=False)["total_count"]
        .sum()
        .rename(columns={"total_count": "supersense_total_count"})
    )

    out = out.merge(totals, on=["term", "decade", "supersense"], how="left")
    out["share_within_supersense"] = out["total_count"] / out["supersense_total_count"]
    out = out.sort_values(
        ["term", "decade", "supersense", "total_count", "lemma"],
        ascending=[True, True, True, False, True]
    )
    out["rank"] = out.groupby(["term", "decade", "supersense"]).cumcount() + 1
    out = out[out["rank"] <= top_n].reset_index(drop=True)
    return out


def make_top_words_global_soft(soft_df: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """
    Top lemmas contributing to each supersense globally (soft assignment).
    """
    out = (
        soft_df.groupby(["term", "supersense", "lemma"], as_index=False)["weighted_token_count"]
        .sum()
    )

    totals = (
        out.groupby(["term", "supersense"], as_index=False)["weighted_token_count"]
        .sum()
        .rename(columns={"weighted_token_count": "supersense_total_weighted_count"})
    )

    out = out.merge(totals, on=["term", "supersense"], how="left")
    out["share_within_supersense"] = (
        out["weighted_token_count"] / out["supersense_total_weighted_count"]
    )
    out = out.sort_values(
        ["term", "supersense", "weighted_token_count", "lemma"],
        ascending=[True, True, False, True]
    )
    out["rank"] = out.groupby(["term", "supersense"]).cumcount() + 1
    out = out[out["rank"] <= top_n].reset_index(drop=True)
    return out


def make_top_words_decade_soft(soft_df: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    """
    Top lemmas contributing to each supersense by decade (soft assignment).
    """
    out = (
        soft_df.groupby(["term", "decade", "supersense", "lemma"], as_index=False)["weighted_token_count"]
        .sum()
    )

    totals = (
        out.groupby(["term", "decade", "supersense"], as_index=False)["weighted_token_count"]
        .sum()
        .rename(columns={"weighted_token_count": "supersense_total_weighted_count"})
    )

    out = out.merge(totals, on=["term", "decade", "supersense"], how="left")
    out["share_within_supersense"] = (
        out["weighted_token_count"] / out["supersense_total_weighted_count"]
    )
    out = out.sort_values(
        ["term", "decade", "supersense", "weighted_token_count", "lemma"],
        ascending=[True, True, True, False, True]
    )
    out["rank"] = out.groupby(["term", "decade", "supersense"]).cumcount() + 1
    out = out[out["rank"] <= top_n].reset_index(drop=True)
    return out


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ----------------------------
    # Load resources
    # ----------------------------
    print("Loading supersense lookup...")
    lookup_df = load_words_predicted(WORDS_PREDICTED_PATH)
    lookup_df.to_csv(OUTPUT_DIR / "adjective_supersense_lookup_parsed.csv", index=False)

    print("Loading AMOD count files...")
    schiz_df = load_amod_file(SCHIZOPHRENIA_FILE)
    schizophrenic_df = load_amod_file(SCHIZOPHRENIC_FILE)
    amod_df = pd.concat([schiz_df, schizophrenic_df], ignore_index=True)

    # ----------------------------
    # Coverage
    # ----------------------------
    print("Computing coverage...")
    coverage_term, coverage_term_year, unmapped = make_coverage_outputs(amod_df, lookup_df)

    coverage_term.to_csv(OUTPUT_DIR / "adjective_supersense_coverage_by_term.csv", index=False)
    coverage_term_year.to_csv(OUTPUT_DIR / "adjective_supersense_coverage_by_term_year.csv", index=False)
    unmapped.to_csv(OUTPUT_DIR / "adjective_supersense_unmapped_adjectives.csv", index=False)

    # ----------------------------
    # HARD outputs
    # ----------------------------
    print("Computing HARD supersense outputs...")
    mapped_hard, year_counts_hard, year_props_hard, decade_counts_hard, decade_props_hard = make_hard_outputs(
        amod_df, lookup_df
    )

    year_counts_hard.to_csv(OUTPUT_DIR / "adjective_supersense_year_counts_hard.csv", index=False)
    year_props_hard.to_csv(OUTPUT_DIR / "adjective_supersense_year_props_hard.csv", index=False)
    decade_counts_hard.to_csv(OUTPUT_DIR / "adjective_supersense_decade_counts_hard.csv", index=False)
    decade_props_hard.to_csv(OUTPUT_DIR / "adjective_supersense_decade_props_hard.csv", index=False)

    # New: top adjectives by supersense (hard)
    print("Computing HARD top-adjective outputs...")
    top_global_hard = make_top_words_global_hard(mapped_hard, top_n=TOP_N)
    top_decade_hard = make_top_words_decade_hard(mapped_hard, top_n=TOP_N)

    top_global_hard.to_csv(OUTPUT_DIR / "adjective_supersense_top_words_global_hard.csv", index=False)
    top_decade_hard.to_csv(OUTPUT_DIR / "adjective_supersense_top_words_decade_hard.csv", index=False)

    # ----------------------------
    # SOFT outputs
    # ----------------------------
    print("Computing SOFT supersense outputs...")
    soft_df, year_counts_soft, year_props_soft, decade_counts_soft, decade_props_soft = make_soft_outputs(
        amod_df, lookup_df
    )

    year_counts_soft.to_csv(OUTPUT_DIR / "adjective_supersense_year_counts_soft.csv", index=False)
    year_props_soft.to_csv(OUTPUT_DIR / "adjective_supersense_year_props_soft.csv", index=False)
    decade_counts_soft.to_csv(OUTPUT_DIR / "adjective_supersense_decade_counts_soft.csv", index=False)
    decade_props_soft.to_csv(OUTPUT_DIR / "adjective_supersense_decade_props_soft.csv", index=False)

    # New: top adjectives by supersense (soft)
    print("Computing SOFT top-adjective outputs...")
    top_global_soft = make_top_words_global_soft(soft_df, top_n=TOP_N)
    top_decade_soft = make_top_words_decade_soft(soft_df, top_n=TOP_N)

    top_global_soft.to_csv(OUTPUT_DIR / "adjective_supersense_top_words_global_soft.csv", index=False)
    top_decade_soft.to_csv(OUTPUT_DIR / "adjective_supersense_top_words_decade_soft.csv", index=False)

    # ----------------------------
    # Summary
    # ----------------------------
    print("\nDone.")
    print(f"Outputs written to: {OUTPUT_DIR}\n")

    print("Coverage by term:")
    print(coverage_term.to_string(index=False))

    print("\nTop adjective files written:")
    print(" - adjective_supersense_top_words_global_hard.csv")
    print(" - adjective_supersense_top_words_decade_hard.csv")
    print(" - adjective_supersense_top_words_global_soft.csv")
    print(" - adjective_supersense_top_words_decade_soft.csv")


if __name__ == "__main__":
    main()