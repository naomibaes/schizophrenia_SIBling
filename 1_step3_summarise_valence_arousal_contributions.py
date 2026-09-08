#!/usr/bin/env python3
# Authors: Naomi Baes & ChatGPT
"""
Summarise global and decade-level word contributions to Valence and Arousal
for a single target, and write a *single* plain-text report with tables.

Expected inputs:
  <output_root>/<target>_valence_arousal_contributions.csv
  <output_root>/<target>_decade_valence_arousal_contributions.csv

OR (if --flat-output was used earlier):
  <output_root>/<target>/<target>_valence_arousal_contributions.csv
  <output_root>/<target>/<target>_decade_valence_arousal_contributions.csv

Output:
  <output_root>/valence_arousal_contributions/<target>_valence_arousal_summary.txt
"""

import os
import argparse
import pandas as pd


def resolve_input_paths(output_root: str, target: str, flat_output: bool):
    """
    Find the global + decade CSVs either directly under output_root (flat)
    or under output_root/target/ (nested).
    """
    if flat_output:
        global_path = os.path.join(
            output_root,
            f"{target}_global_valence_arousal_contributions.csv"
        )
        decade_path = os.path.join(
            output_root,
            f"{target}_decade_valence_arousal_contributions.csv"
        )
    else:
        tdir = os.path.join(output_root, target)
        global_path = os.path.join(
            tdir,
            f"{target}_valence_arousal_contributions.csv"
        )
        decade_path = os.path.join(
            tdir,
            f"{target}_decade_valence_arousal_contributions.csv"
        )

    if not os.path.exists(global_path):
        raise FileNotFoundError(f"Missing global contributions file: {global_path}")
    if not os.path.exists(decade_path):
        raise FileNotFoundError(f"Missing decade contributions file: {decade_path}")

    return global_path, decade_path


def ensure_output_dir(output_root: str) -> str:
    """
    Make a folder <output_root>/valence_arousal_contributions.
    """
    out = os.path.join(output_root, "valence_arousal_contributions")
    os.makedirs(out, exist_ok=True)
    return out


def add_share_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add share-of-change columns for valence and arousal.

    Absolute share:
        lemma absolute contribution / total absolute contribution

    Signed share:
        lemma signed contribution / total signed contribution

    Directional shares:
        share within negative contributors
        share within positive contributors
    """
    df = df.copy()

    # ----------------------------
    # Valence
    # ----------------------------
    val_abs_total = df["abs_valence_contribution"].sum()
    val_signed_total = df["valence_contribution"].sum()

    if val_abs_total != 0:
        df["valence_share_abs"] = df["abs_valence_contribution"] / val_abs_total
        df["valence_share_abs_pct"] = 100 * df["valence_share_abs"]
    else:
        df["valence_share_abs"] = 0.0
        df["valence_share_abs_pct"] = 0.0

    if val_signed_total != 0:
        df["valence_share_signed"] = df["valence_contribution"] / val_signed_total
        df["valence_share_signed_pct"] = 100 * df["valence_share_signed"]
    else:
        df["valence_share_signed"] = 0.0
        df["valence_share_signed_pct"] = 0.0

    val_neg = df["valence_contribution"] < 0
    val_pos = df["valence_contribution"] > 0

    val_neg_total = df.loc[val_neg, "abs_valence_contribution"].sum()
    val_pos_total = df.loc[val_pos, "abs_valence_contribution"].sum()

    df["valence_share_neg_pct"] = 0.0
    df["valence_share_pos_pct"] = 0.0

    if val_neg_total != 0:
        df.loc[val_neg, "valence_share_neg_pct"] = (
            100 * df.loc[val_neg, "abs_valence_contribution"] / val_neg_total
        )

    if val_pos_total != 0:
        df.loc[val_pos, "valence_share_pos_pct"] = (
            100 * df.loc[val_pos, "abs_valence_contribution"] / val_pos_total
        )

    # ----------------------------
    # Arousal
    # ----------------------------
    aro_abs_total = df["abs_arousal_contribution"].sum()
    aro_signed_total = df["arousal_contribution"].sum()

    if aro_abs_total != 0:
        df["arousal_share_abs"] = df["abs_arousal_contribution"] / aro_abs_total
        df["arousal_share_abs_pct"] = 100 * df["arousal_share_abs"]
    else:
        df["arousal_share_abs"] = 0.0
        df["arousal_share_abs_pct"] = 0.0

    if aro_signed_total != 0:
        df["arousal_share_signed"] = df["arousal_contribution"] / aro_signed_total
        df["arousal_share_signed_pct"] = 100 * df["arousal_share_signed"]
    else:
        df["arousal_share_signed"] = 0.0
        df["arousal_share_signed_pct"] = 0.0

    aro_neg = df["arousal_contribution"] < 0
    aro_pos = df["arousal_contribution"] > 0

    aro_neg_total = df.loc[aro_neg, "abs_arousal_contribution"].sum()
    aro_pos_total = df.loc[aro_pos, "abs_arousal_contribution"].sum()

    df["arousal_share_neg_pct"] = 0.0
    df["arousal_share_pos_pct"] = 0.0

    if aro_neg_total != 0:
        df.loc[aro_neg, "arousal_share_neg_pct"] = (
            100 * df.loc[aro_neg, "abs_arousal_contribution"] / aro_neg_total
        )

    if aro_pos_total != 0:
        df.loc[aro_pos, "arousal_share_pos_pct"] = (
            100 * df.loc[aro_pos, "abs_arousal_contribution"] / aro_pos_total
        )

    return df


def format_table(df: pd.DataFrame, cols, max_rows: int):
    """
    Convert df[cols] into a nicely readable table string for the TXT report.
    """
    if df.empty:
        return "(no data)\n"

    df = df[cols].head(max_rows).copy()

    # Nicely format percentage columns if present
    pct_cols = [c for c in df.columns if c.endswith("_pct")]
    for col in pct_cols:
        df[col] = df[col].map(lambda x: f"{x:.2f}")

    return df.to_string(index=False)


def apply_time_filter_global(global_df: pd.DataFrame, start_year, end_year):
    """
    Filter the global contributions to the chosen time window.
    These rows normally represent a word's earliest and latest-year relative frequencies.
    The global CSV can contain columns like rel_freq_early, rel_freq_late,
    and also the 'year' column if modified earlier.
    """
    if start_year is None and end_year is None:
        return global_df

    # If the script was modified upstream to carry 'year', filter on it.
    if "year" in global_df.columns:
        if start_year is not None:
            global_df = global_df[global_df["year"] >= start_year]
        if end_year is not None:
            global_df = global_df[global_df["year"] <= end_year]

    return global_df


def apply_time_filter_decade(decade_df: pd.DataFrame, start_year, end_year):
    """
    Filter decade contributions by whether the decade *overlaps* the chosen
    time window [start_year, end_year], rather than requiring the label itself
    to fall inside the window.
    """
    if start_year is None and end_year is None:
        return decade_df

    if "decade_start" in decade_df.columns:
        if start_year is not None:
            decade_df = decade_df[decade_df["decade_start"] + 9 >= start_year]
        if end_year is not None:
            decade_df = decade_df[decade_df["decade_start"] <= end_year]

    return decade_df


def main():
    ap = argparse.ArgumentParser(
        description="Summarise valence/arousal global + decade contributions "
                    "for a single target into a TXT report."
    )
    ap.add_argument(
        "--target", required=True,
        help="Target term name, e.g. 'schizophrenia'"
    )
    ap.add_argument(
        "--output-root", default="output",
        help="Directory where contribution CSVs live."
    )
    ap.add_argument(
        "--flat-output", action="store_true",
        help="Set if previous script placed CSVs directly in output-root."
    )
    ap.add_argument(
        "--top-n", type=int, default=20,
        help="Number of top contributors to show in each section."
    )
    ap.add_argument(
        "--start-year", type=int, default=None,
        help="Earliest year to include in summaries (optional)."
    )
    ap.add_argument(
        "--end-year", type=int, default=None,
        help="Latest year to include in summaries (optional)."
    )

    args = ap.parse_args()

    # -------------------------------------------------------------------------
    # Resolve input paths
    # -------------------------------------------------------------------------
    global_path, decade_path = resolve_input_paths(
        args.output_root, args.target, args.flat_output
    )

    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    global_df = pd.read_csv(global_path)
    decade_df = pd.read_csv(decade_path)

    # -------------------------------------------------------------------------
    # Time filtering (start/end year truncation)
    # -------------------------------------------------------------------------
    global_df = apply_time_filter_global(
        global_df, args.start_year, args.end_year
    )
    decade_df = apply_time_filter_decade(
        decade_df, args.start_year, args.end_year
    )

    # If empty after filtering, warn clearly
    if global_df.empty:
        raise SystemExit(
            f"After applying time window, global contributions are empty. "
            f"Try adjusting --start-year / --end-year."
        )
    if decade_df.empty:
        print("⚠ Warning: decade-level contributions empty after filtering.")

    # -------------------------------------------------------------------------
    # Add share-of-change columns
    # -------------------------------------------------------------------------
    global_df = add_share_columns(global_df)
    if not decade_df.empty:
        decade_df = (
            decade_df
            .groupby("decade_start", group_keys=False)
            .apply(add_share_columns)
            .reset_index(drop=True)
        )

    # -------------------------------------------------------------------------
    # Prepare output
    # -------------------------------------------------------------------------
    out_dir = ensure_output_dir(args.output_root)
    txt_path = os.path.join(
        out_dir, f"{args.target}_valence_arousal_summary.txt"
    )

    # -------------------------------------------------------------------------
    # Sort global contributions
    # -------------------------------------------------------------------------
    global_val = global_df.sort_values(
        "abs_valence_contribution", ascending=False
    )
    global_aro = global_df.sort_values(
        "abs_arousal_contribution", ascending=False
    )

    # -------------------------------------------------------------------------
    # Write TXT summary
    # -------------------------------------------------------------------------
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Valence & Arousal contributions for target: {args.target}\n")
        f.write("=" * 90 + "\n\n")

        # ---------------------------------------------------------------------
        # GLOBAL CONTRIBUTIONS
        # ---------------------------------------------------------------------
        f.write("GLOBAL CONTRIBUTIONS (within selected time window)\n")
        f.write("-" * 90 + "\n\n")

        f.write(f"Top {args.top_n} global contributors to VALENCE\n")
        f.write("-" * 90 + "\n")
        f.write(
            format_table(
                global_val,
                [
                    "word",
                    "valence_dev",
                    "delta_rel_freq",
                    "valence_contribution",
                    "abs_valence_contribution",
                    "valence_share_abs_pct",
                    "valence_share_neg_pct",
                    "valence_share_pos_pct",
                    "total_count",
                ],
                args.top_n,
            )
        )
        f.write("\n\n")

        f.write(f"Top {args.top_n} global contributors to AROUSAL\n")
        f.write("-" * 90 + "\n")
        f.write(
            format_table(
                global_aro,
                [
                    "word",
                    "arousal_dev",
                    "delta_rel_freq",
                    "arousal_contribution",
                    "abs_arousal_contribution",
                    "arousal_share_abs_pct",
                    "arousal_share_neg_pct",
                    "arousal_share_pos_pct",
                    "total_count",
                ],
                args.top_n,
            )
        )
        f.write("\n\n")

        # ---------------------------------------------------------------------
        # DECADE-LEVEL CONTRIBUTIONS
        # ---------------------------------------------------------------------
        f.write("DECADE-LEVEL CONTRIBUTIONS (selected decades only)\n")
        f.write("=" * 90 + "\n\n")

        if decade_df.empty:
            f.write("(No decade-level data in this time window.)\n")
        else:
            for decade, df_dec in sorted(
                decade_df.groupby("decade_start"), key=lambda x: x[0]
            ):
                f.write(f"Decade: {decade}s\n")
                f.write("-" * 90 + "\n")

                dec_val = df_dec.sort_values(
                    "abs_valence_contribution", ascending=False
                )
                dec_aro = df_dec.sort_values(
                    "abs_arousal_contribution", ascending=False
                )

                f.write(f"Top {args.top_n} contributors to VALENCE in {decade}s\n")
                f.write("-" * 60 + "\n")
                f.write(
                    format_table(
                        dec_val,
                        [
                            "word",
                            "valence_dev",
                            "delta_rel_freq",
                            "valence_contribution",
                            "abs_valence_contribution",
                            "valence_share_abs_pct",
                            "valence_share_neg_pct",
                            "valence_share_pos_pct",
                            "total_count",
                        ],
                        args.top_n,
                    )
                )
                f.write("\n\n")

                f.write(f"Top {args.top_n} contributors to AROUSAL in {decade}s\n")
                f.write("-" * 60 + "\n")
                f.write(
                    format_table(
                        dec_aro,
                        [
                            "word",
                            "arousal_dev",
                            "delta_rel_freq",
                            "arousal_contribution",
                            "abs_arousal_contribution",
                            "arousal_share_abs_pct",
                            "arousal_share_neg_pct",
                            "arousal_share_pos_pct",
                            "total_count",
                        ],
                        args.top_n,
                    )
                )
                f.write("\n\n")

    print(f"\nTXT summary written to:\n{txt_path}\n")


if __name__ == "__main__":
    main()