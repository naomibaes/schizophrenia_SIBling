"""
Plot stacked affective trend panels for contributor-analysis slide.

Creates three vertically stacked plots:
1. schizophrenia  - Valence / Sentiment
2. schizophrenia  - Arousal / Intensity
3. schizophrenic  - Arousal / Intensity

Run from the project root, e.g.:

python scripts/plot_contributor_affective_trends.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union, Dict, Tuple, List

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# -----------------------------
# Paths
# -----------------------------

VALENCE_SCHIZOPHRENIA_CSV = "output/SIB_trends/schizophrenia_annual_valence_indices.csv"
AROUSAL_SCHIZOPHRENIA_CSV = "output/SIB_trends/schizophrenia_annual_arousal_indices.csv"
AROUSAL_SCHIZOPHRENIC_CSV = "output/SIB_trends/schizophrenic_annual_arousal_indices.csv"

OUT_PATH = "output/plots/contributor_affective_trends_stacked.png"


# -----------------------------
# Reading helpers
# -----------------------------

def read_index_series(
    csv_path: Union[str, Path],
    *,
    year_col: str = "year",
    mean_col: str,
    se_col: Optional[str] = None,
    term_col: Optional[str] = "target",
    term_value: Optional[str] = None,
) -> pd.DataFrame:
    """
    Read an annual SIB index CSV and return one row per year.

    Expected columns:
    - year_col, e.g. "year"
    - mean_col, e.g. "avg_valence_index" or "avg_arousal_index"
    - optional se_col, e.g. "se_valence_index" or "se_arousal_index"
    - optional term_col, e.g. "target"

    If duplicate rows occur per year, means are averaged.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    required = [year_col, mean_col]
    if se_col is not None:
        required.append(se_col)

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns in {csv_path.name}: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )

    if term_col is not None and term_col in df.columns and term_value is not None:
        df = df[df[term_col].astype(str) == str(term_value)].copy()

    keep_cols = [year_col, mean_col]
    if se_col is not None:
        keep_cols.append(se_col)

    df = df[keep_cols].copy()

    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df[mean_col] = pd.to_numeric(df[mean_col], errors="coerce")

    if se_col is not None:
        df[se_col] = pd.to_numeric(df[se_col], errors="coerce")

    df = df.dropna(subset=[year_col, mean_col])
    df[year_col] = df[year_col].astype(int)

    # Collapse duplicates, if any
    agg_dict = {mean_col: "mean"}
    if se_col is not None:
        agg_dict[se_col] = "mean"

    df = (
        df.groupby(year_col, as_index=False)
          .agg(agg_dict)
          .sort_values(year_col)
          .reset_index(drop=True)
    )

    return df


# -----------------------------
# Plotting helpers
# -----------------------------

def style_axis(
    ax,
    *,
    xlim: Tuple[int, int] = (1985, 2025),
    tick_every: int = 5,
    tick_rotation: int = 45,
    tick_fs: int = 9,
    label_fs: int = 10,
    show_xlabel: bool = False,
    y_label: str = "",
) -> None:
    """Apply consistent slide-friendly styling."""
    ax.set_xlim(*xlim)

    ticks = list(range(xlim[0], xlim[1] + 1, tick_every))
    ax.set_xticks(ticks)

    if show_xlabel:
        ax.set_xlabel("Year", fontsize=label_fs)
        ax.set_xticklabels([str(t) for t in ticks], rotation=tick_rotation, ha="right")
    else:
        ax.set_xticklabels([])

    ax.set_ylabel(y_label, fontsize=label_fs)

    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(False)


def plot_index_panel(
    ax,
    df: pd.DataFrame,
    *,
    year_col: str = "year",
    mean_col: str,
    se_col: Optional[str],
    color: str,
    linestyle: str = "-",
    panel_label: str,
    y_label: str,
    ylim: Optional[Tuple[float, float]] = None,
    show_xlabel: bool = False,
    xlim: Tuple[int, int] = (1985, 2025),
) -> None:
    """Plot one annual index series with optional 95% CI ribbon."""
    years = df[year_col].to_numpy()
    means = df[mean_col].to_numpy()

    ax.plot(
        years,
        means,
        color=color,
        linestyle=linestyle,
        linewidth=2.1,
    )

    if se_col is not None and se_col in df.columns:
        ses = df[se_col].to_numpy()
        lower = means - 1.96 * ses
        upper = means + 1.96 * ses
        ax.fill_between(
            years,
            lower,
            upper,
            color=color,
            alpha=0.16,
            linewidth=0,
        )

    if ylim is not None:
        ax.set_ylim(*ylim)

    style_axis(
        ax,
        xlim=xlim,
        show_xlabel=show_xlabel,
        y_label=y_label,
    )

    # Panel label inside plot
    ax.text(
        0.01,
        0.92,
        panel_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
    )


# -----------------------------
# Main figure
# -----------------------------

def make_stacked_contributor_trend_plot(
    *,
    out_path: Union[str, Path] = OUT_PATH,
    dpi: int = 300,
    figsize: Tuple[float, float] = (4.3, 5.2),
    xlim: Tuple[int, int] = (1985, 2025),
) -> None:
    """
    Create a three-panel stacked figure for the contributor-analysis slide.
    """

    # Read data
    schizophrenia_valence = read_index_series(
        VALENCE_SCHIZOPHRENIA_CSV,
        mean_col="avg_valence_index",
        se_col="se_valence_index",
        term_col="target",
        term_value="schizophrenia",
    )

    schizophrenia_arousal = read_index_series(
        AROUSAL_SCHIZOPHRENIA_CSV,
        mean_col="avg_arousal_index",
        se_col="se_arousal_index",
        term_col="target",
        term_value="schizophrenia",
    )

    schizophrenic_arousal = read_index_series(
        AROUSAL_SCHIZOPHRENIC_CSV,
        mean_col="avg_arousal_index",
        se_col="se_arousal_index",
        term_col="target",
        term_value="schizophrenic",
    )

    # Create figure
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=figsize,
        dpi=dpi,
        sharex=True,
    )

    # 1. schizophrenia sentiment / valence
    plot_index_panel(
        axes[0],
        schizophrenia_valence,
        mean_col="avg_valence_index",
        se_col="se_valence_index",
        color="#2ca02c",
        linestyle="-",
        panel_label="schizophrenia: Sentiment",
        y_label="Valence",
        ylim=None,
        show_xlabel=False,
        xlim=xlim,
    )

    # 2. schizophrenia intensity / arousal
    plot_index_panel(
        axes[1],
        schizophrenia_arousal,
        mean_col="avg_arousal_index",
        se_col="se_arousal_index",
        color="#d62728",
        linestyle="-",
        panel_label="schizophrenia: Intensity",
        y_label="Arousal",
        ylim=(4.15, 4.40),
        show_xlabel=False,
        xlim=xlim,
    )

    # 3. schizophrenic intensity / arousal
    plot_index_panel(
        axes[2],
        schizophrenic_arousal,
        mean_col="avg_arousal_index",
        se_col="se_arousal_index",
        color="#b22222",
        linestyle="--",
        panel_label="schizophrenic: Intensity",
        y_label="Arousal",
        ylim=(4.15, 4.40),
        show_xlabel=True,
        xlim=xlim,
    )

    fig.align_ylabels(axes)

    # Tighten for PowerPoint slide use
    fig.subplots_adjust(
        left=0.18,
        right=0.98,
        top=0.98,
        bottom=0.16,
        hspace=0.22,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)

    plt.close(fig)

    print(f"Saved: {out_path}")
    print(f"Saved: {out_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    make_stacked_contributor_trend_plot()