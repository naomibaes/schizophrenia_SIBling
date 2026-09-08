#!/usr/bin/env python3
# Authors: Naomi Baes and ChatGPT
"""
Compute annual Valence and Arousal indices from per-year cooccurrence CSVs,
and derive per-collocate contributions to overall change in Valence/Arousal
at both the global level and within user-defined phases.

Phases can be supplied at runtime by repeating:
    --phase DIMENSION:LABEL:START_YEAR:END_YEAR

Lemmas can be excluded from the contributor analyses at runtime with:
    --exclude-lemmas LEMMA [LEMMA ...]

Excluded lemmas are retained when the annual Valence and Arousal indices are
calculated, but they are removed before contributor relative frequencies,
percentage shares, and rankings are calculated. This is useful for excluding
the query terms themselves from analyses of their surrounding context.

For example:
    --exclude-lemmas narcissism narcissistic narcissist
    --phase valence:decreasing_valence:1996:2025
    --phase arousal:increasing_arousal:1981:1994
    --phase arousal:decreasing_arousal:2003:2025

Input layout (produced by Step 2):
    <input_root>/<target>/<target>_<YEAR>_cooccurrences.csv
Each cooccurrence file has columns: 'cooccurrence', 'count'

Warriner ratings CSV must have columns:
    'word', 'V.Mean.Sum', 'A.Mean.Sum'

Outputs (default nested):
    <output_root>/<target>/<target>_annual_valence_indices.csv
    <output_root>/<target>/<target>_annual_arousal_indices.csv
    <output_root>/<target>/<target>_global_valence_arousal_contributions.csv
    <output_root>/<target>/<target>_phase_valence_arousal_contributions.csv

With --flat-output (no per-target folder):
    <output_root>/<target>_annual_valence_indices.csv
    <output_root>/<target>_annual_arousal_indices.csv
    <output_root>/<target>_global_valence_arousal_contributions.csv
    <output_root>/<target>_phase_valence_arousal_contributions.csv
"""

import os
import re
import argparse
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------
# DEFAULT PHASE SPLITS
# ---------------------------------------------------------------------
# These are retained as backwards-compatible defaults. When one or more
# --phase arguments are supplied, the command-line phases override these
# defaults for the selected target. Years are inclusive.
#
# Example structure:
# PHASES = {
#     "schizophrenia": {
#         "valence": [
#             ("declining_valence", 1985, 2005),
#             ("rebounding_valence", 2005, 2025),
#         ],
#         "arousal": [
#             ("higher_arousal", 1985, 2005),
#             ("lower_arousal", 2005, 2025),
#         ],
#     },
#     "schizophrenic": {
#         "arousal": [
#             ("higher_arousal", 1985, 2003),
#             ("lower_arousal", 2003, 2025),
#         ],
#     },
# }

PHASES: Dict[str, Dict[str, List[Tuple[str, int, int]]]] = {
    "schizophrenia": {
        "valence": [
            ("declining_valence", 1985, 2004),
            ("rebounding_valence", 2005, 2025),
        ],
        "arousal": [
            ("higher_arousal", 1985, 2004),
            ("lower_arousal", 2005, 2025),
        ],
    },
    "schizophrenic": {
        "arousal": [
            ("higher_arousal", 1985, 2002),
            ("lower_arousal", 2003, 2025),
        ],
    },
}


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def load_warriner_ratings(filename: str) -> pd.DataFrame:
    df = pd.read_csv(filename)
    required = {"word", "V.Mean.Sum", "A.Mean.Sum"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Warriner ratings missing columns: {sorted(missing)}")
    df["word"] = df["word"].astype(str).str.lower()
    return df[["word", "V.Mean.Sum", "A.Mean.Sum"]]


def extract_file_details(filename: str) -> Tuple[str, int]:
    """
    From <target>_<YEAR>_cooccurrences.csv -> (<target>, YEAR).
    Robust to extra underscores in <target> by taking the last 4-digit token as the year.
    """
    base = os.path.basename(filename).replace(".csv", "")
    parts = base.split("_")
    year = None
    for p in reversed(parts):
        if re.fullmatch(r"\d{4}", p):
            year = int(p)
            break
    if year is None:
        raise ValueError(f"Year not found in filename: {filename}")
    target = "_".join(parts[:parts.index(str(year))])
    return target, year


def parse_phase_specs(
    phase_specs: Optional[List[str]],
) -> Dict[str, List[Tuple[str, int, int]]]:
    """
    Parse repeatable command-line phase specifications.

    Each specification must use:
        DIMENSION:LABEL:START_YEAR:END_YEAR

    Valid dimensions are "valence" and "arousal".
    """

    phases: Dict[str, List[Tuple[str, int, int]]] = {}

    for spec in phase_specs or []:
        parts = spec.split(":")

        if len(parts) != 4:
            raise ValueError(
                f"Invalid --phase '{spec}'. Expected "
                f"DIMENSION:LABEL:START_YEAR:END_YEAR."
            )

        dimension, label, start_text, end_text = (
            part.strip() for part in parts
        )
        dimension = dimension.casefold()

        if dimension not in {"valence", "arousal"}:
            raise ValueError(
                f"Invalid phase dimension '{dimension}' in '{spec}'. "
                f"Use 'valence' or 'arousal'."
            )

        if not label:
            raise ValueError(
                f"Phase label cannot be empty in '{spec}'."
            )

        try:
            start_year = int(start_text)
            end_year = int(end_text)
        except ValueError as exc:
            raise ValueError(
                f"Phase years must be integers in '{spec}'."
            ) from exc

        if start_year > end_year:
            raise ValueError(
                f"Phase start year {start_year} exceeds end year "
                f"{end_year} in '{spec}'."
            )

        phases.setdefault(dimension, []).append(
            (label, start_year, end_year)
        )

    return phases


def normalize(val: float, min_val: float = 1.0, max_val: float = 9.0) -> float:
    """Normalize a Warriner rating (1-9) to 0-1."""
    return (val - min_val) / (max_val - min_val)


def compute_weighted_index(
    cooccurrences_df: pd.DataFrame,
    warriner_df: pd.DataFrame,
    rating_col: str
) -> Tuple[float, float, float, float]:
    """
    Generic weighted mean + SE for a Warriner column (e.g., 'V.Mean.Sum' or 'A.Mean.Sum').
    Returns: (mean, se, normalized_mean_0to1, normalized_se_0to1)
    """
    merged = pd.merge(
        cooccurrences_df.astype({"cooccurrence": str}),
        warriner_df[["word", rating_col]],
        left_on="cooccurrence",
        right_on="word",
        how="inner",
    )

    if merged.empty:
        return 0.0, 0.0, 0.0, 0.0

    merged["weighted"] = merged["count"] * merged[rating_col]
    total_count = merged["count"].sum()
    mean = merged["weighted"].sum() / total_count if total_count > 0 else 0.0

    merged["sqdiff"] = (merged[rating_col] - mean) ** 2 * merged["count"]
    variance = merged["sqdiff"].sum() / total_count if total_count > 0 else 0.0
    se = np.sqrt(variance / total_count) if total_count > 0 else 0.0

    norm_mean = normalize(mean)
    norm_se = se / (9 - 1)
    return mean, se, norm_mean, norm_se


def collect_target_dirs(input_root: str, only_target: Optional[str]) -> List[str]:
    if only_target:
        return [os.path.join(input_root, only_target)]
    return [
        os.path.join(input_root, d)
        for d in os.listdir(input_root)
        if os.path.isdir(os.path.join(input_root, d))
    ]


def get_output_dir(output_root: str, target_name: str, flat_output: bool) -> str:
    out_dir = output_root if flat_output else os.path.join(output_root, target_name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def compute_share_columns(df: pd.DataFrame, contrib_col: str, prefix: str) -> pd.DataFrame:
    """
    Add absolute, negative, and positive share columns to a contribution dataframe.
    """
    df = df.copy()

    abs_total = df[contrib_col].abs().sum()
    neg_total = df.loc[df[contrib_col] < 0, contrib_col].abs().sum()
    pos_total = df.loc[df[contrib_col] > 0, contrib_col].abs().sum()

    df[f"{prefix}_share_abs_pct"] = np.where(
        abs_total > 0, 100 * df[contrib_col].abs() / abs_total, 0.0
    )
    df[f"{prefix}_share_neg_pct"] = np.where(
        (df[contrib_col] < 0) & (neg_total > 0),
        100 * df[contrib_col].abs() / neg_total,
        0.0,
    )
    df[f"{prefix}_share_pos_pct"] = np.where(
        (df[contrib_col] > 0) & (pos_total > 0),
        100 * df[contrib_col].abs() / pos_total,
        0.0,
    )
    return df


def apply_thresholds(
    df: pd.DataFrame,
    dev_col: str,
    contrib_col: str,
    min_dev: float,
    min_total_count: float,
    min_delta_rel_freq: float,
) -> pd.DataFrame:
    """
    Apply thresholds and sort by absolute contribution descending.
    """
    if df.empty:
        return df

    mask = np.ones(len(df), dtype=bool)

    if min_dev > 0.0:
        mask &= df[dev_col].abs() >= min_dev
    if min_total_count > 0.0:
        mask &= df["total_count"] >= min_total_count
    if min_delta_rel_freq > 0.0:
        mask &= df["delta_rel_freq"].abs() >= min_delta_rel_freq

    df = df[mask].copy()
    abs_col = f"abs_{contrib_col}"
    df[abs_col] = df[contrib_col].abs()
    df = df.sort_values(abs_col, ascending=False)
    return df


# ---------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------
def process_one_target(
    target_dir: str,
    output_root: str,
    warriner_df: pd.DataFrame,
    flat_output: bool = False,
    min_valence_dev: float = 0.0,
    min_arousal_dev: float = 0.0,
    min_total_count: float = 0.0,
    min_delta_rel_freq: float = 0.0,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    excluded_lemmas: Optional[List[str]] = None,
    phases: Optional[
        Dict[str, List[Tuple[str, int, int]]]
    ] = None,
) -> Tuple[Optional[str], Optional[str], Tuple[Optional[str], Optional[str]]]:
    """
    Process a single target folder:
      - Compute annual valence/arousal indices
      - Compute collocate contributions to overall change (global)
      - Compute collocate contributions by user-defined phases

    Thresholds are applied to contribution files only. Excluded lemmas are
    also removed from contribution calculations only; they remain part of the
    annual Valence and Arousal indices.
    """

    excluded_lemma_set = {
        str(lemma).strip().casefold()
        for lemma in (excluded_lemmas or [])
        if str(lemma).strip()
    }

    all_csvs = [
        os.path.join(target_dir, f)
        for f in os.listdir(target_dir)
        if f.endswith("_cooccurrences.csv")
    ]

    if not all_csvs:
        print(f"⚠ No cooccurrence files in {target_dir}")
        return None, None, (None, None)

    file_years: List[Tuple[str, int]] = []
    for fp in all_csvs:
        _, y = extract_file_details(fp)
        if start_year is not None and y < start_year:
            continue
        if end_year is not None and y > end_year:
            continue
        file_years.append((fp, y))

    if not file_years:
        print(f"⚠ No cooccurrence files in range for {target_dir}")
        return None, None, (None, None)

    years = [y for _, y in file_years]
    earliest_year = min(years)
    latest_year = max(years)

    val_rows, aro_rows = [], []

    # Global stats: word -> stats across entire filtered span
    global_stats: Dict[str, Dict[str, float]] = {}

    # Per-year word relative frequencies for phase computations
    yearly_word_stats: Dict[int, Dict[str, Dict[str, float]]] = {}

    target_name = os.path.basename(target_dir)

    for fp, year in tqdm(
        sorted(file_years, key=lambda t: t[1]),
        desc=f"Processing {target_name}"
    ):
        try:
            df = pd.read_csv(fp, dtype={"cooccurrence": str})
            target, _ = extract_file_details(fp)
            df["cooccurrence"] = (
                df["cooccurrence"].astype(str).str.strip().str.casefold()
            )

            v_mean, v_se, v_norm, v_norm_se = compute_weighted_index(
                df, warriner_df, "V.Mean.Sum"
            )
            a_mean, a_se, a_norm, a_norm_se = compute_weighted_index(
                df, warriner_df, "A.Mean.Sum"
            )

            val_rows.append(
                {
                    "target": target,
                    "year": int(year),
                    "avg_valence_index": v_mean,
                    "se_valence_index": v_se,
                    "normalized_valence_index": v_norm,
                    "normalized_se_valence_index": v_norm_se,
                }
            )
            aro_rows.append(
                {
                    "target": target,
                    "year": int(year),
                    "avg_arousal_index": a_mean,
                    "se_arousal_index": a_se,
                    "normalized_arousal_index": a_norm,
                    "normalized_se_arousal_index": a_norm_se,
                }
            )

            merged = pd.merge(
                df.astype({"cooccurrence": str}),
                warriner_df,
                left_on="cooccurrence",
                right_on="word",
                how="inner",
            )

            # The annual indices above intentionally use all Warriner-matched
            # terms. For contributor analyses, remove query terms (or any
            # other user-supplied lemmas) before computing relative
            # frequencies, contribution scores, shares, and rankings.
            if excluded_lemma_set:
                merged = merged[
                    ~merged["cooccurrence"].isin(excluded_lemma_set)
                ].copy()

            if merged.empty:
                continue

            total_count_year = merged["count"].sum()
            if total_count_year == 0:
                continue

            merged["rel_freq"] = merged["count"] / total_count_year
            yearly_word_stats[year] = {}

            for _, row in merged.iterrows():
                w = row["cooccurrence"]
                v = float(row["V.Mean.Sum"])
                a = float(row["A.Mean.Sum"])
                c = float(row["count"])
                p = float(row["rel_freq"])

                yearly_word_stats[year][w] = {
                    "valence": v,
                    "arousal": a,
                    "count": c,
                    "rel_freq": p,
                }

                gstats = global_stats.setdefault(
                    w,
                    {
                        "valence": v,
                        "arousal": a,
                        "total_count": 0.0,
                        "p_early": 0.0,
                        "p_late": 0.0,
                    },
                )
                gstats["valence"] = v
                gstats["arousal"] = a
                gstats["total_count"] += c
                if year == earliest_year:
                    gstats["p_early"] = p
                if year == latest_year:
                    gstats["p_late"] = p

        except Exception as e:
            print(f"Error processing {fp}: {e}")

    if not val_rows:
        print(f"⚠ No valid rows for {target_dir}")
        return None, None, (None, None)

    out_dir = get_output_dir(output_root, target_name, flat_output)

    # -----------------------------------------------------------------
    # Annual index files
    # -----------------------------------------------------------------
    val_df = pd.DataFrame(val_rows).sort_values(["target", "year"])
    val_path = os.path.join(out_dir, f"{target_name}_annual_valence_indices.csv")
    val_df.to_csv(val_path, index=False)

    aro_df = pd.DataFrame(aro_rows).sort_values(["target", "year"])
    aro_path = os.path.join(out_dir, f"{target_name}_annual_arousal_indices.csv")
    aro_df.to_csv(aro_path, index=False)

    # -----------------------------------------------------------------
    # Global contributions
    # -----------------------------------------------------------------
    mean_val = warriner_df["V.Mean.Sum"].mean()
    mean_aro = warriner_df["A.Mean.Sum"].mean()

    global_rows = []
    for word, s in global_stats.items():
        p_early = float(s.get("p_early", 0.0))
        p_late = float(s.get("p_late", 0.0))
        delta_p = p_late - p_early

        val = float(s["valence"])
        aro = float(s["arousal"])
        val_dev = val - mean_val
        aro_dev = aro - mean_aro

        val_contrib = val_dev * delta_p
        aro_contrib = aro_dev * delta_p

        global_rows.append(
            {
                "target": target_name,
                "word": word,
                "valence": val,
                "arousal": aro,
                "valence_dev": val_dev,
                "arousal_dev": aro_dev,
                "rel_freq_early": p_early,
                "rel_freq_late": p_late,
                "delta_rel_freq": delta_p,
                "total_count": s["total_count"],
                "valence_contribution": val_contrib,
                "arousal_contribution": aro_contrib,
            }
        )

    global_df = pd.DataFrame(global_rows)

    if not global_df.empty:
        global_val_df = global_df[
            [
                "target", "word", "valence", "valence_dev",
                "rel_freq_early", "rel_freq_late", "delta_rel_freq",
                "total_count", "valence_contribution"
            ]
        ].copy()
        global_val_df = apply_thresholds(
            global_val_df,
            dev_col="valence_dev",
            contrib_col="valence_contribution",
            min_dev=min_valence_dev,
            min_total_count=min_total_count,
            min_delta_rel_freq=min_delta_rel_freq,
        )
        global_val_df = compute_share_columns(
            global_val_df, "valence_contribution", "valence"
        )

        global_aro_df = global_df[
            [
                "target", "word", "arousal", "arousal_dev",
                "rel_freq_early", "rel_freq_late", "delta_rel_freq",
                "total_count", "arousal_contribution"
            ]
        ].copy()
        global_aro_df = apply_thresholds(
            global_aro_df,
            dev_col="arousal_dev",
            contrib_col="arousal_contribution",
            min_dev=min_arousal_dev,
            min_total_count=min_total_count,
            min_delta_rel_freq=min_delta_rel_freq,
        )
        global_aro_df = compute_share_columns(
            global_aro_df, "arousal_contribution", "arousal"
        )

        global_merged = pd.merge(
            global_val_df,
            global_aro_df,
            on=["target", "word", "rel_freq_early", "rel_freq_late", "delta_rel_freq", "total_count"],
            how="outer",
        )
    else:
        global_merged = pd.DataFrame()

    global_path = os.path.join(
        out_dir, f"{target_name}_global_valence_arousal_contributions.csv"
    )
    global_merged.to_csv(global_path, index=False)

    # -----------------------------------------------------------------
    # Phase contributions
    # -----------------------------------------------------------------
    phase_rows = []

    target_phases = (
        phases
        if phases is not None
        else PHASES.get(target_name, {})
    )

    if not target_phases:
        print(
            f"⚠ No phases configured for {target_name}. "
            f"Supply one or more --phase arguments to create "
            f"phase-level contributions."
        )

    for dimension in ["valence", "arousal"]:
        dim_phases = target_phases.get(dimension, [])
        if not dim_phases:
            continue

        for phase_label, phase_start, phase_end in dim_phases:
            phase_years = sorted(
                y for y in yearly_word_stats.keys()
                if phase_start <= y <= phase_end
            )

            if len(phase_years) < 2:
                print(
                    f"⚠ Skipping {target_name} {dimension} phase '{phase_label}' "
                    f"because fewer than 2 years were found in range {phase_start}-{phase_end}."
                )
                continue

            phase_earliest = min(phase_years)
            phase_latest = max(phase_years)

            all_words = set()
            for y in phase_years:
                all_words.update(yearly_word_stats[y].keys())

            for word in all_words:
                early_stats = yearly_word_stats.get(phase_earliest, {}).get(word, {})
                late_stats = yearly_word_stats.get(phase_latest, {}).get(word, {})

                p_early = float(early_stats.get("rel_freq", 0.0))
                p_late = float(late_stats.get("rel_freq", 0.0))
                delta_p = p_late - p_early

                total_count = 0.0
                rating_val = None

                for y in phase_years:
                    ystats = yearly_word_stats.get(y, {}).get(word)
                    if ystats is not None:
                        total_count += float(ystats.get("count", 0.0))
                        if rating_val is None:
                            rating_val = float(ystats[dimension])

                if rating_val is None:
                    continue

                if dimension == "valence":
                    dev = rating_val - mean_val
                    contrib = dev * delta_p
                else:
                    dev = rating_val - mean_aro
                    contrib = dev * delta_p

                phase_rows.append(
                    {
                        "target": target_name,
                        "dimension": dimension,
                        "phase": phase_label,
                        "phase_start": phase_start,
                        "phase_end": phase_end,
                        "observed_start_year": phase_earliest,
                        "observed_end_year": phase_latest,
                        "word": word,
                        "rating": rating_val,
                        "deviation": dev,
                        "rel_freq_early": p_early,
                        "rel_freq_late": p_late,
                        "delta_rel_freq": delta_p,
                        "total_count": total_count,
                        "contribution": contrib,
                    }
                )

    phase_columns = [
        "target",
        "dimension",
        "phase",
        "phase_start",
        "phase_end",
        "observed_start_year",
        "observed_end_year",
        "word",
        "rating",
        "deviation",
        "rel_freq_early",
        "rel_freq_late",
        "delta_rel_freq",
        "total_count",
        "contribution",
    ]

    # Supplying columns prevents a zero-byte CSV when no phases are defined.
    phase_df = pd.DataFrame(phase_rows, columns=phase_columns)

    if not phase_df.empty:
        out_phase_chunks = []

        for dimension in ["valence", "arousal"]:
            sub = phase_df[phase_df["dimension"] == dimension].copy()
            if sub.empty:
                continue

            min_dev = min_valence_dev if dimension == "valence" else min_arousal_dev
            sub = apply_thresholds(
                sub,
                dev_col="deviation",
                contrib_col="contribution",
                min_dev=min_dev,
                min_total_count=min_total_count,
                min_delta_rel_freq=min_delta_rel_freq,
            )
            sub = compute_share_columns(sub, "contribution", dimension)
            out_phase_chunks.append(sub)

        phase_df = pd.concat(out_phase_chunks, ignore_index=True) if out_phase_chunks else pd.DataFrame()

        if not phase_df.empty:
            phase_df = phase_df.sort_values(
                ["dimension", "phase_start", "phase", "abs_contribution"],
                ascending=[True, True, True, False]
            )

    phase_path = os.path.join(
        out_dir, f"{target_name}_phase_valence_arousal_contributions.csv"
    )
    phase_df.to_csv(phase_path, index=False)

    print(f"✓ Saved: {val_path}")
    print(f"✓ Saved: {aro_path}")
    print(f"✓ Saved (global): {global_path}")
    print(f"✓ Saved (phases): {phase_path}")

    return val_path, aro_path, (global_path, phase_path)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Compute annual Valence and Arousal indices per target, "
            "and collocate contributions to overall change (global and by phase)."
        )
    )
    ap.add_argument(
        "--input-root",
        default="output/cooccurrences_by_year",
        help="Root containing per-target subfolders of cooccurrence CSVs.",
    )
    ap.add_argument(
        "--target",
        default=None,
        help="Single target (subfolder name). If omitted, process all targets.",
    )
    ap.add_argument(
        "--ratings-file",
        default="./resources/warriner_rat.csv",
        help="CSV with columns: word, V.Mean.Sum, A.Mean.Sum",
    )
    ap.add_argument(
        "--output-root",
        default="./output/valence_arousal_contributions",
        help="Output root folder.",
    )
    ap.add_argument(
        "--flat-output",
        action="store_true",
        help="Write outputs directly under output-root instead of per-target subfolders.",
    )

    ap.add_argument(
        "--min-valence-dev",
        type=float,
        default=0.0,
        help="Minimum |valence deviation| for a collocate to be retained (default: 0).",
    )
    ap.add_argument(
        "--min-arousal-dev",
        type=float,
        default=0.0,
        help="Minimum |arousal deviation| for a collocate to be retained (default: 0).",
    )
    ap.add_argument(
        "--min-total-count",
        type=float,
        default=0.0,
        help="Minimum total raw count across selected span for a collocate to be retained (default: 0).",
    )
    ap.add_argument(
        "--min-delta-rel-freq",
        type=float,
        default=0.0,
        help="Minimum |delta relative frequency| for a collocate to be retained (default: 0).",
    )

    ap.add_argument(
        "--start-year",
        type=int,
        default=None,
        help="Earliest year to include (optional).",
    )
    ap.add_argument(
        "--end-year",
        type=int,
        default=None,
        help="Latest year to include (optional).",
    )

    ap.add_argument(
        "--phase",
        action="append",
        default=[],
        metavar="DIMENSION:LABEL:START_YEAR:END_YEAR",
        help=(
            "Inclusive phase window. Repeat for multiple phases. "
            "Valid dimensions are valence and arousal. When supplied, "
            "these phases override the script's default PHASES entry "
            "for the selected target."
        ),
    )

    ap.add_argument(
        "--exclude-lemmas",
        nargs="+",
        default=[],
        metavar="LEMMA",
        help=(
            "One or more lemmas to exclude from global and phase contributor "
            "calculations. Annual Valence and Arousal indices are unchanged. "
            "Example: --exclude-lemmas narcissism narcissistic narcissist"
        ),
    )

    args = ap.parse_args()

    if args.phase and not args.target:
        ap.error("--phase requires --target so phases apply to one target.")

    try:
        command_line_phases = parse_phase_specs(args.phase)
    except ValueError as exc:
        ap.error(str(exc))

    if command_line_phases:
        print("Using command-line phase definitions:")
        for dimension, phase_list in command_line_phases.items():
            for label, phase_start, phase_end in phase_list:
                print(
                    f"  {dimension}: {label} "
                    f"({phase_start}–{phase_end})"
                )
        print()

    excluded_lemmas = sorted(
        {
            str(lemma).strip().casefold()
            for lemma in args.exclude_lemmas
            if str(lemma).strip()
        }
    )

    if excluded_lemmas:
        print(
            "Excluding from contributor analyses: "
            + ", ".join(excluded_lemmas)
        )
        print()

    output_root = args.output_root or args.input_root
    warriner = load_warriner_ratings(args.ratings_file)

    target_dirs = collect_target_dirs(args.input_root, args.target)
    if not target_dirs:
        raise SystemExit(f"No target directories found under {args.input_root}")

    for td in target_dirs:
        process_one_target(
            td,
            output_root,
            warriner_df=warriner,
            flat_output=args.flat_output,
            min_valence_dev=args.min_valence_dev,
            min_arousal_dev=args.min_arousal_dev,
            min_total_count=args.min_total_count,
            min_delta_rel_freq=args.min_delta_rel_freq,
            start_year=args.start_year,
            end_year=args.end_year,
            excluded_lemmas=excluded_lemmas,
            phases=(
                command_line_phases
                if args.phase
                else None
            ),
        )


if __name__ == "__main__":
    main()
