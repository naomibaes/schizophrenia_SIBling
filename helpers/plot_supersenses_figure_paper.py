#!/usr/bin/env python3
"""
Paper-ready plots for adjective supersense trends.

Input:
    output/indices_complementary/adjective_supersense_decade_props_soft.csv

Output:
    output/plots/

Main outputs:
    supersense_stacked_area_soft_decades_all.{png,pdf}
    supersense_difference_soft_decades_all.{png,pdf}
    supersense_plot_data_soft_decades_all.csv
    supersense_difference_data_soft_decades_all.csv

    supersense_stacked_area_soft_decades_key.{png,pdf}
    supersense_difference_soft_decades_key.{png,pdf}
    supersense_plot_data_soft_decades_key.csv
    supersense_difference_data_soft_decades_key.csv
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
INPUT_FILE = Path("output/indices_complementary/adjective_supersense_decade_props_soft.csv")
OUTPUT_DIR = Path("output/plots/supersenses")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------------
# Supersenses
# -------------------------------------------------------------------
ALL_SUPERSENSES = [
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

KEY_SUPERSENSES = [
    "FEELING",
    "MIND",
    "BEHAVIOR",
    "BODY",
    "SOCIAL",
]

# Fixed order for decades
DECADE_ORDER = ["1980s", "1990s", "2000s", "2010s", "2020s"]


# -------------------------------------------------------------------
# Plot styling
# -------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 600,
})


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def load_data(path: Path, supersenses_to_keep: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"term", "decade", "supersense", "prop"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df = df.copy()
    df["term"] = df["term"].astype(str).str.strip().str.lower()
    df["decade"] = df["decade"].astype(str).str.strip()
    df["supersense"] = df["supersense"].astype(str).str.strip().str.upper()
    df["prop"] = pd.to_numeric(df["prop"], errors="coerce").fillna(0.0)

    df = df[df["supersense"].isin(supersenses_to_keep)].copy()
    df["decade"] = pd.Categorical(df["decade"], categories=DECADE_ORDER, ordered=True)
    df = df.sort_values(["term", "decade", "supersense"]).reset_index(drop=True)
    return df


def complete_grid(df: pd.DataFrame, supersenses_to_keep: list[str]) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [["schizophrenia", "schizophrenic"], DECADE_ORDER, supersenses_to_keep],
        names=["term", "decade", "supersense"]
    )

    out = (
        df.set_index(["term", "decade", "supersense"])
          .reindex(idx, fill_value=0.0)
          .reset_index()
    )
    out["decade"] = pd.Categorical(out["decade"], categories=DECADE_ORDER, ordered=True)
    return out


def save_plot(fig, out_base: Path):
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")


def style_axes(ax, add_ygrid: bool = False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if add_ygrid:
        ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)


def make_stacked_area_plot(
    df: pd.DataFrame,
    supersenses_to_plot: list[str],
    out_base: Path,
    title: str | None,
    legend_title: str | None = None,
):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.2), sharex=True, sharey=True)

    for ax, term, panel_title in zip(
        axes,
        ["schizophrenia", "schizophrenic"],
        ["A. schizophrenia", "B. schizophrenic"]
    ):
        d = df[df["term"] == term].copy()

        wide = (
            d.pivot_table(
                index="decade",
                columns="supersense",
                values="prop",
                aggfunc="sum",
                fill_value=0.0
            )
            .reindex(DECADE_ORDER)
        )

        for ss in supersenses_to_plot:
            if ss not in wide.columns:
                wide[ss] = 0.0

        wide = wide[supersenses_to_plot]

        ax.stackplot(
            wide.index.astype(str),
            [wide[c].values for c in wide.columns],
            labels=wide.columns,
            alpha=0.9
        )

        ax.set_title(panel_title, loc="left")
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, wide.sum(axis=1).max() * 1.05)
        style_axes(ax, add_ygrid=True)

    axes[-1].set_xlabel("Decade")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title=legend_title,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(len(labels), 5),
        frameon=False
    )

    if title:
        fig.suptitle(title, y=0.98)

    plt.tight_layout(rect=[0, 0.08, 1, 0.95 if title else 1])
    save_plot(fig, out_base)
    plt.show()
    plt.close(fig)


def make_difference_plot(
    df: pd.DataFrame,
    supersenses_to_plot: list[str],
    out_base: Path,
    title: str | None,
    ylabel: str = "Difference in supersense proportion\n(schizophrenia − schizophrenic)",
    legend_title: str | None = None,
):
    wide = (
        df.pivot_table(
            index=["decade", "supersense"],
            columns="term",
            values="prop",
            aggfunc="sum",
            fill_value=0.0
        )
        .reset_index()
    )

    if "schizophrenia" not in wide.columns:
        wide["schizophrenia"] = 0.0
    if "schizophrenic" not in wide.columns:
        wide["schizophrenic"] = 0.0

    wide["diff"] = wide["schizophrenia"] - wide["schizophrenic"]
    wide["decade"] = pd.Categorical(wide["decade"], categories=DECADE_ORDER, ordered=True)
    wide = wide.sort_values(["supersense", "decade"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 6.4))

    for ss in supersenses_to_plot:
        sub = wide[wide["supersense"] == ss].copy()
        ax.plot(
            sub["decade"].astype(str),
            sub["diff"],
            marker="o",
            linewidth=2.8,
            label=ss
        )

    ax.axhline(0, color="black", linewidth=1.4, linestyle="--", alpha=0.8)
    if title:
        ax.set_title(title, loc="left")
    ax.set_xlabel("Decade")
    ax.set_ylabel(ylabel)

    style_axes(ax, add_ygrid=True)

    ax.legend(
        title=legend_title,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.33),
        ncol=min(len(supersenses_to_plot), 5),
        frameon=False
    )

    plt.tight_layout(rect=[0, 0.12, 1, 1])
    save_plot(fig, out_base)
    plt.show()
    plt.close(fig)

    return wide


def run_variant(
    variant_name: str,
    supersenses_to_plot: list[str],
    stacked_title: str | None,
    diff_title: str | None,
):
    print(f"\nRunning variant: {variant_name}")

    df = load_data(INPUT_FILE, supersenses_to_plot)
    df = complete_grid(df, supersenses_to_plot)

    # Save plotting data
    df.to_csv(
        OUTPUT_DIR / f"supersense_plot_data_soft_decades_{variant_name}.csv",
        index=False
    )

    # Stacked area
    make_stacked_area_plot(
        df=df,
        supersenses_to_plot=supersenses_to_plot,
        out_base=OUTPUT_DIR / f"supersense_stacked_area_soft_decades_{variant_name}",
        title=stacked_title,
        legend_title="Supersense"
    )

    # Difference plot
    diff_df = make_difference_plot(
        df=df,
        supersenses_to_plot=supersenses_to_plot,
        out_base=OUTPUT_DIR / f"supersense_difference_soft_decades_{variant_name}",
        title=diff_title,
        legend_title="Supersense"
    )

    diff_df.to_csv(
        OUTPUT_DIR / f"supersense_difference_data_soft_decades_{variant_name}.csv",
        index=False
    )


def main():
    # ---------------------------------------------------------------
    # ALL supersenses version
    # ---------------------------------------------------------------
    run_variant(
        variant_name="all",
        supersenses_to_plot=ALL_SUPERSENSES,
        stacked_title="Adjectival supersense composition over time (soft assignment, all supersenses)",
        diff_title="Difference in adjectival supersense proportions (all supersenses)",
    )

    # ---------------------------------------------------------------
    # KEY supersenses version
    # ---------------------------------------------------------------
    run_variant(
        variant_name="key",
        supersenses_to_plot=KEY_SUPERSENSES,
        stacked_title="Adjectival supersense composition over time (soft assignment, key supersenses)",
        diff_title=None,  # remove title for the main paper plot
    )

    print("\nDone.")
    print(f"Plots written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()