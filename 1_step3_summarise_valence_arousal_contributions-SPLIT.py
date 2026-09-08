#!/usr/bin/env python3
# Authors: Naomi Baes & ChatGPT
"""
Summarise global and phase-level word contributions to Valence and Arousal
for one target, and write a single plain-text report.

This script is paired with:
    1_step3_compute_valence_arousal-index_top-words-SPLIT.py

Expected inputs with --flat-output:
    <output_root>/<target>_global_valence_arousal_contributions.csv
    <output_root>/<target>_phase_valence_arousal_contributions.csv

Expected inputs without --flat-output:
    <output_root>/<target>/<target>_global_valence_arousal_contributions.csv
    <output_root>/<target>/<target>_phase_valence_arousal_contributions.csv

Output with --flat-output:
    <output_root>/<target>_valence_arousal_summary.txt

Output without --flat-output:
    <output_root>/<target>/<target>_valence_arousal_summary.txt

All phase labels and year ranges are read directly from the phase CSV. They do
not need to be repeated in this summarisation command.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


GLOBAL_DIMENSIONS: Dict[str, Dict[str, str]] = {
    "valence": {
        "deviation": "valence_dev",
        "contribution": "valence_contribution",
    },
    "arousal": {
        "deviation": "arousal_dev",
        "contribution": "arousal_contribution",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Summarise global and phase-level valence/arousal "
            "contributions for a single target."
        )
    )

    parser.add_argument(
        "--target",
        required=True,
        help="Target term name, for example 'Narcissism'.",
    )

    parser.add_argument(
        "--output-root",
        default="output/valence_arousal_contributions",
        help=(
            "Directory containing contribution CSVs "
            "(default: output/valence_arousal_contributions)."
        ),
    )

    parser.add_argument(
        "--flat-output",
        action="store_true",
        help=(
            "Use this when the computation script wrote files directly "
            "inside output-root."
        ),
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help=(
            "Number of contributors in the net direction to report "
            "for each measure/phase (default: 10)."
        ),
    )

    parser.add_argument(
        "--opposing-n",
        type=int,
        default=5,
        help=(
            "Number of contributors opposing the net direction to report "
            "for each measure/phase (default: 5; use 0 to omit)."
        ),
    )

    args = parser.parse_args()

    if args.top_n < 1:
        parser.error("--top-n must be at least 1.")

    if args.opposing_n < 0:
        parser.error("--opposing-n cannot be negative.")

    return args


def resolve_paths(
    output_root: str,
    target: str,
    flat_output: bool,
) -> Tuple[Path, Path, Path]:
    root = Path(output_root)
    data_dir = root if flat_output else root / target

    global_path = (
        data_dir
        / f"{target}_global_valence_arousal_contributions.csv"
    )
    phase_path = (
        data_dir
        / f"{target}_phase_valence_arousal_contributions.csv"
    )
    report_path = (
        data_dir
        / f"{target}_valence_arousal_summary.txt"
    )

    missing = [
        path
        for path in (global_path, phase_path)
        if not path.is_file()
    ]

    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing required contribution file(s):\n"
            f"{missing_text}\n"
            "Check --output-root, --target, and --flat-output."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    return global_path, phase_path, report_path


def read_nonempty_csv(path: Path, description: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"The {description} file has no columns: {path}. "
            "Rerun the computation script with valid --phase arguments."
        ) from exc

    if df.empty:
        raise ValueError(
            f"The {description} file contains no rows: {path}. "
            "Rerun the computation script with phase ranges containing "
            "at least two observed years."
        )

    return df


def require_columns(
    df: pd.DataFrame,
    required: List[str],
    description: str,
) -> None:
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise KeyError(
            f"The {description} file is missing required columns: "
            f"{missing}"
        )


def prepare_contributions(
    df: pd.DataFrame,
    contribution_col: str,
) -> pd.DataFrame:
    """
    Convert contributions to numeric and calculate shares within one
    measure/phase. Shares are recalculated here so every phase sums within
    itself rather than across all phases.
    """
    out = df.copy()
    out[contribution_col] = pd.to_numeric(
        out[contribution_col], errors="coerce"
    )
    out = out.dropna(subset=[contribution_col]).copy()

    out["abs_contribution_summary"] = out[contribution_col].abs()

    abs_total = out["abs_contribution_summary"].sum()
    negative_total = out.loc[
        out[contribution_col] < 0,
        "abs_contribution_summary",
    ].sum()
    positive_total = out.loc[
        out[contribution_col] > 0,
        "abs_contribution_summary",
    ].sum()

    out["absolute_share_pct_summary"] = 0.0
    out["directional_share_pct_summary"] = 0.0

    if abs_total > 0:
        out["absolute_share_pct_summary"] = (
            100 * out["abs_contribution_summary"] / abs_total
        )

    negative_mask = out[contribution_col] < 0
    positive_mask = out[contribution_col] > 0

    if negative_total > 0:
        out.loc[
            negative_mask,
            "directional_share_pct_summary",
        ] = (
            100
            * out.loc[negative_mask, "abs_contribution_summary"]
            / negative_total
        )

    if positive_total > 0:
        out.loc[
            positive_mask,
            "directional_share_pct_summary",
        ] = (
            100
            * out.loc[positive_mask, "abs_contribution_summary"]
            / positive_total
        )

    return out


def split_by_net_direction(
    df: pd.DataFrame,
    contribution_col: str,
    top_n: int,
    opposing_n: int,
) -> Tuple[str, float, pd.DataFrame, pd.DataFrame]:
    net_contribution = df[contribution_col].sum()

    if net_contribution > 0:
        net_direction = "increase"
        primary = df[df[contribution_col] > 0]
        opposing = df[df[contribution_col] < 0]
    elif net_contribution < 0:
        net_direction = "decrease"
        primary = df[df[contribution_col] < 0]
        opposing = df[df[contribution_col] > 0]
    else:
        net_direction = "no net change"
        primary = df
        opposing = df.iloc[0:0]

    primary = primary.sort_values(
        "abs_contribution_summary", ascending=False
    ).head(top_n)

    opposing = opposing.sort_values(
        "abs_contribution_summary", ascending=False
    ).head(opposing_n)

    return net_direction, net_contribution, primary, opposing


def format_number(value) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.6g}"


def format_table(
    df: pd.DataFrame,
    columns: List[str],
    rename: Dict[str, str],
) -> str:
    if df.empty:
        return "(none)"

    available = [column for column in columns if column in df.columns]
    table = df[available].copy().rename(columns=rename)

    for column in table.columns:
        if column == "word":
            continue
        if pd.api.types.is_numeric_dtype(table[column]):
            table[column] = table[column].map(format_number)

    return table.to_string(index=False)


def write_directional_section(
    report,
    df: pd.DataFrame,
    contribution_col: str,
    deviation_col: str,
    top_n: int,
    opposing_n: int,
) -> None:
    prepared = prepare_contributions(df, contribution_col)

    (
        net_direction,
        net_contribution,
        primary,
        opposing,
    ) = split_by_net_direction(
        prepared,
        contribution_col,
        top_n,
        opposing_n,
    )

    report.write(
        f"Net contribution: {net_contribution:.6g} "
        f"({net_direction})\n\n"
    )

    report.write(
        f"Top {top_n} contributors in the net direction\n"
    )
    report.write("-" * 72 + "\n")
    report.write(
        format_table(
            primary,
            [
                "word",
                deviation_col,
                "delta_rel_freq",
                contribution_col,
                "directional_share_pct_summary",
                "absolute_share_pct_summary",
                "total_count",
            ],
            {
                deviation_col: "deviation",
                contribution_col: "contribution",
                "directional_share_pct_summary": "direction_share_pct",
                "absolute_share_pct_summary": "absolute_share_pct",
            },
        )
    )
    report.write("\n\n")

    if opposing_n > 0:
        report.write(
            f"Top {opposing_n} contributors opposing the net direction\n"
        )
        report.write("-" * 72 + "\n")
        report.write(
            format_table(
                opposing,
                [
                    "word",
                    deviation_col,
                    "delta_rel_freq",
                    contribution_col,
                    "directional_share_pct_summary",
                    "absolute_share_pct_summary",
                    "total_count",
                ],
                {
                    deviation_col: "deviation",
                    contribution_col: "contribution",
                    "directional_share_pct_summary": (
                        "direction_share_pct"
                    ),
                    "absolute_share_pct_summary": (
                        "absolute_share_pct"
                    ),
                },
            )
        )
        report.write("\n\n")


def main():
    args = parse_args()

    global_path, phase_path, report_path = resolve_paths(
        args.output_root,
        args.target,
        args.flat_output,
    )

    global_df = read_nonempty_csv(
        global_path, "global contributions"
    )
    phase_df = read_nonempty_csv(
        phase_path, "phase contributions"
    )

    require_columns(
        global_df,
        [
            "word",
            "valence_dev",
            "arousal_dev",
            "delta_rel_freq",
            "valence_contribution",
            "arousal_contribution",
            "total_count",
        ],
        "global contributions",
    )

    require_columns(
        phase_df,
        [
            "dimension",
            "phase",
            "phase_start",
            "phase_end",
            "observed_start_year",
            "observed_end_year",
            "word",
            "deviation",
            "delta_rel_freq",
            "contribution",
            "total_count",
        ],
        "phase contributions",
    )

    with report_path.open("w", encoding="utf-8") as report:
        report.write(
            f"Valence and arousal contributions for: {args.target}\n"
        )
        report.write("=" * 90 + "\n\n")

        report.write("GLOBAL CONTRIBUTIONS\n")
        report.write("=" * 90 + "\n\n")

        for dimension, config in GLOBAL_DIMENSIONS.items():
            report.write(f"{dimension.upper()}\n")
            report.write("-" * 90 + "\n")
            write_directional_section(
                report,
                global_df,
                config["contribution"],
                config["deviation"],
                args.top_n,
                args.opposing_n,
            )

        report.write("PHASE-LEVEL CONTRIBUTIONS\n")
        report.write("=" * 90 + "\n\n")

        group_columns = [
            "dimension",
            "phase",
            "phase_start",
            "phase_end",
            "observed_start_year",
            "observed_end_year",
        ]

        grouped_phases = phase_df.groupby(
            group_columns,
            sort=True,
            dropna=False,
        )

        for group_values, phase_group in grouped_phases:
            (
                dimension,
                phase_label,
                phase_start,
                phase_end,
                observed_start,
                observed_end,
            ) = group_values

            report.write(
                f"{str(dimension).upper()}: {phase_label}\n"
            )
            report.write(
                f"Specified years: {int(phase_start)}–{int(phase_end)}; "
                f"observed years: {int(observed_start)}–"
                f"{int(observed_end)}\n"
            )
            report.write("-" * 90 + "\n")

            write_directional_section(
                report,
                phase_group,
                "contribution",
                "deviation",
                args.top_n,
                args.opposing_n,
            )

    print("Summary inputs:")
    print(f"  Global: {global_path}")
    print(f"  Phases: {phase_path}")
    print(f"\nTXT summary written to:\n{report_path}\n")


if __name__ == "__main__":
    main()
