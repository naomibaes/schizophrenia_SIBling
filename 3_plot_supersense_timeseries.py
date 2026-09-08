#!/usr/bin/env python3
"""
Plot adjective supersense trends over time for schizophrenia / schizophrenic.

Reads outputs from:
    output/adjective_supersenses/

Expected input files:
    adjective_supersense_year_props_hard.csv
    adjective_supersense_decade_props_hard.csv
    adjective_supersense_year_props_soft.csv
    adjective_supersense_decade_props_soft.csv

Creates figures in:
    output/adjective_supersenses/plots/

Plots:
1) One yearly line plot per target (all supersenses)
2) One decade line plot per target (all supersenses)
3) One yearly difference plot for selected supersenses:
       schizophrenia - schizophrenic
4) One decade difference plot for selected supersenses
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
INPUT_DIR = Path("output/adjective_supersenses")
OUTPUT_DIR = INPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR_FILE_HARD = INPUT_DIR / "adjective_supersense_year_props_hard.csv"
DECADE_FILE_HARD = INPUT_DIR / "adjective_supersense_decade_props_hard.csv"

YEAR_FILE_SOFT = INPUT_DIR / "adjective_supersense_year_props_soft.csv"
DECADE_FILE_SOFT = INPUT_DIR / "adjective_supersense_decade_props_soft.csv"


# -------------------------------------------------------------------
# Supersenses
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

# These are often the most interpretable for your framing analysis
DIAGNOSTIC_SUPERSENSES = [
    "FEELING",
    "MIND",
    "BEHAVIOR",
    "SOCIAL",
    "BODY",
    "MISCELLANEOUS",
]


# -------------------------------------------------------------------
# Utilities
# -------------------------------------------------------------------
def load_props(path: Path, time_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"term", "supersense", "prop", time_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    df = df.copy()
    df["term"] = df["term"].astype(str).str.strip().str.lower()
    df["supersense"] = df["supersense"].astype(str).str.strip().str.upper()
    df["prop"] = pd.to_numeric(df["prop"], errors="coerce").fillna(0.0)

    if time_col == "year":
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df = df.dropna(subset=["year"])
        df["year"] = df["year"].astype(int)

    return df


def ensure_all_series(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """
    Fill missing supersense rows with prop=0 so lines don't disappear.
    Done separately within each term.
    """
    out = []

    for term, dft in df.groupby("term"):
        if time_col == "year":
            all_times = sorted(dft["year"].unique())
        else:
            all_times = sorted(dft["decade"].unique())

        idx = pd.MultiIndex.from_product(
            [[term], all_times, SUPER_SENSES],
            names=["term", time_col, "supersense"]
        )

        filled = (
            dft.set_index(["term", time_col, "supersense"])
               .reindex(idx, fill_value=0)
               .reset_index()
        )
        out.append(filled)

    return pd.concat(out, ignore_index=True)


def plot_target_lines(
    df: pd.DataFrame,
    time_col: str,
    target: str,
    out_path: Path,
    title: str,
    selected_supersenses=None,
):
    d = df[df["term"] == target].copy()

    if selected_supersenses is None:
        selected_supersenses = SUPER_SENSES

    plt.figure(figsize=(11, 6))

    for ss in selected_supersenses:
        sub = d[d["supersense"] == ss].sort_values(time_col)
        if sub.empty:
            continue
        plt.plot(sub[time_col], sub["prop"], marker="o", linewidth=1.8, label=ss)

    plt.title(title)
    plt.xlabel(time_col.capitalize())
    plt.ylabel("Proportion of adjectival modifiers")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


def make_difference_df(df: pd.DataFrame, time_col: str, selected_supersenses):
    """
    Build difference dataframe:
        schizophrenia - schizophrenic
    """
    d = df[df["supersense"].isin(selected_supersenses)].copy()

    wide = (
        d.pivot_table(
            index=[time_col, "supersense"],
            columns="term",
            values="prop",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )

    if "schizophrenia" not in wide.columns:
        wide["schizophrenia"] = 0.0
    if "schizophrenic" not in wide.columns:
        wide["schizophrenic"] = 0.0

    wide["diff"] = wide["schizophrenia"] - wide["schizophrenic"]
    return wide


def plot_difference_lines(
    diff_df: pd.DataFrame,
    time_col: str,
    out_path: Path,
    title: str,
):
    plt.figure(figsize=(10, 6))

    for ss in sorted(diff_df["supersense"].unique()):
        sub = diff_df[diff_df["supersense"] == ss].sort_values(time_col)
        plt.plot(sub[time_col], sub["diff"], marker="o", linewidth=2, label=ss)

    plt.axhline(0, linewidth=1)
    plt.title(title)
    plt.xlabel(time_col.capitalize())
    plt.ylabel("Difference in proportion\n(schizophrenia - schizophrenic)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


def run_suite(label: str, year_file: Path, decade_file: Path):
    print(f"Loading {label} yearly data from {year_file}")
    year_df = load_props(year_file, "year")
    year_df = ensure_all_series(year_df, "year")

    print(f"Loading {label} decade data from {decade_file}")
    decade_df = load_props(decade_file, "decade")
    decade_df = ensure_all_series(decade_df, "decade")

    # ---------------------------------------------------------------
    # Per-target yearly plots
    # ---------------------------------------------------------------
    for term in ["schizophrenia", "schizophrenic"]:
        plot_target_lines(
            year_df,
            time_col="year",
            target=term,
            out_path=OUTPUT_DIR / f"{term}_supersense_yearly_{label}.png",
            title=f"{term}: yearly adjective supersense proportions ({label})",
            selected_supersenses=SUPER_SENSES,
        )

    # ---------------------------------------------------------------
    # Per-target decade plots
    # ---------------------------------------------------------------
    for term in ["schizophrenia", "schizophrenic"]:
        plot_target_lines(
            decade_df,
            time_col="decade",
            target=term,
            out_path=OUTPUT_DIR / f"{term}_supersense_decade_{label}.png",
            title=f"{term}: decade-level adjective supersense proportions ({label})",
            selected_supersenses=SUPER_SENSES,
        )

    # ---------------------------------------------------------------
    # Difference plots for selected supersenses
    # ---------------------------------------------------------------
    year_diff = make_difference_df(
        year_df,
        time_col="year",
        selected_supersenses=DIAGNOSTIC_SUPERSENSES,
    )
    plot_difference_lines(
        year_diff,
        time_col="year",
        out_path=OUTPUT_DIR / f"supersense_difference_yearly_{label}.png",
        title=f"Yearly supersense difference ({label}): schizophrenia - schizophrenic",
    )

    decade_diff = make_difference_df(
        decade_df,
        time_col="decade",
        selected_supersenses=DIAGNOSTIC_SUPERSENSES,
    )
    plot_difference_lines(
        decade_diff,
        time_col="decade",
        out_path=OUTPUT_DIR / f"supersense_difference_decade_{label}.png",
        title=f"Decade supersense difference ({label}): schizophrenia - schizophrenic",
    )

    # ---------------------------------------------------------------
    # Also save the difference tables
    # ---------------------------------------------------------------
    year_diff.to_csv(
        OUTPUT_DIR / f"supersense_difference_yearly_{label}.csv",
        index=False
    )
    decade_diff.to_csv(
        OUTPUT_DIR / f"supersense_difference_decade_{label}.csv",
        index=False
    )

    print(f"Finished plotting {label} outputs.")


def main():
    run_suite("hard", YEAR_FILE_HARD, DECADE_FILE_HARD)
    run_suite("soft", YEAR_FILE_SOFT, DECADE_FILE_SOFT)

    print("\nDone.")
    print(f"Plots written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()