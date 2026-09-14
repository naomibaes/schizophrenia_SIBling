from pathlib import Path
from typing import Dict, Optional, Union, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_index_time_series_on_ax(
    ax: plt.Axes,
    csv_path: Union[str, List[str]],
    mean_col: str,
    se_col: Optional[str] = None,
    ci_lo_col: Optional[str] = None,
    ci_hi_col: Optional[str] = None,
    band: str = "ci",          # "ci" (default) or "se"
    ci_z: float = 1.96,        # 95% normal-approx CI multiplier
    year_col: str = "year",
    term_col: Optional[str] = None,
    term_values: Optional[List[str]] = None,
    # styling
    index_color: Optional[str] = "C0",
    term_linestyles: Optional[Dict[str, str]] = None,
    term_colors: Optional[Dict[str, str]] = None,
    term_rename: Optional[Dict[str, str]] = None,
    line_width: float = 2.8,
    shade_alpha: float = 0.18,
    legend_loc: str = "best",
    # labels
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    legend_suffix: str = "",
    # axes & ticks
    yearly_ticks: bool = False,
    tick_every: int = 1,
    tick_alignment: str = "center",
    tick_rotation: float = 45.0,
    tick_direction: str = "out",
    show_grid: bool = False,
    only_axes_spines: bool = True,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    # font sizes
    label_fs: Optional[int] = None,
    tick_fs: Optional[int] = None,
    legend_fs: Optional[int] = None,
):
    """Plot one or more index time series onto an existing Axes with SE or CI bands."""
    band = (band or "ci").lower()
    if band not in {"ci", "se"}:
        raise ValueError("band must be 'ci' or 'se'.")

    paths = [csv_path] if isinstance(csv_path, str) else list(csv_path)
    frames = []
    for i, p in enumerate(paths):
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"CSV not found: {p}")
        dfp = pd.read_csv(p)
        dfp.columns = [c.strip() for c in dfp.columns]

        if (term_col is None) or (term_col not in dfp.columns):
            injected = (term_values[i] if term_values and i < len(term_values) else p.stem)
            dfp["_injected_term"] = injected
        frames.append(dfp)

    df = pd.concat(frames, ignore_index=True)

    if term_col and term_col in df.columns:
        term_column = term_col
    elif "_injected_term" in df.columns:
        term_column = "_injected_term"
    elif "term" in df.columns:
        term_column = "term"
    elif "target" in df.columns:
        term_column = "target"
    else:
        term_column = "_single_series"
        df[term_column] = "series"

    # Required columns
    for c in [mean_col, year_col, term_column]:
        if c not in df.columns:
            raise KeyError(f"Expected column '{c}' not found. Available: {list(df.columns)}")

    has_se = bool(se_col) and (se_col in df.columns)
    has_ci = bool(ci_lo_col) and bool(ci_hi_col) and (ci_lo_col in df.columns) and (ci_hi_col in df.columns)

    # Keep originals for style/color lookups; rename later for legend
    df["_orig_term_for_style"] = df[term_column].astype(str)
    df["_orig_term_for_color"] = df[term_column].astype(str)

    if term_rename:
        df[term_column] = df[term_column].replace(term_rename)

    # Linestyles
    if term_linestyles:
        style_map = {str(k).lower(): v for k, v in term_linestyles.items()}
    else:
        styles_cycle = ["-", "--", "-.", ":"]
        uniq = list(df["_orig_term_for_style"].astype(str).unique())
        style_map = {t.lower(): styles_cycle[i % len(styles_cycle)] for i, t in enumerate(uniq)}

    # Colors
    color_map = {}
    if term_colors:
        for k, v in term_colors.items():
            color_map[str(k).lower()] = v

    legend_terms = list(df[term_column].dropna().unique())
    default_palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])

    for i, displayed_term in enumerate(legend_terms):
        dft = df[df[term_column] == displayed_term].copy()
        if dft.empty:
            continue

        dft = dft.sort_values(year_col)

        years = pd.to_numeric(dft[year_col], errors="coerce").astype("Int64").to_numpy()
        mean = pd.to_numeric(dft[mean_col], errors="coerce").to_numpy()

        se = pd.to_numeric(dft[se_col], errors="coerce").to_numpy() if has_se else None
        lo = pd.to_numeric(dft[ci_lo_col], errors="coerce").to_numpy() if has_ci else None
        hi = pd.to_numeric(dft[ci_hi_col], errors="coerce").to_numpy() if has_ci else None

        mask = ~(pd.isna(years) | np.isnan(mean))
        years, mean = years[mask].astype(int), mean[mask]
        if has_se:
            se = se[mask]
        if has_ci:
            lo = lo[mask]
            hi = hi[mask]

        if years.size == 0:
            continue

        orig_key = str(dft["_orig_term_for_style"].iloc[0]).lower()
        ls = style_map.get(orig_key, "-")

        orig_color_key = str(dft["_orig_term_for_color"].iloc[0]).lower()
        disp_color_key = str(displayed_term).lower()
        col = (color_map.get(orig_color_key)
               or color_map.get(disp_color_key)
               or (index_color if index_color is not None else default_palette[i % len(default_palette)]))

        ax.plot(
            years, mean,
            linestyle=ls,
            linewidth=line_width,
            color=col,
            label=f"{displayed_term}{legend_suffix}"
        )

        # --- Bands (prefer explicit CI bounds; else derive from SE) ---
        if has_ci:
            ax.fill_between(years, lo, hi, alpha=shade_alpha, linewidth=0, color=col)
        elif has_se and se is not None:
            half = (ci_z * se) if band == "ci" else se
            ax.fill_between(years, mean - half, mean + half, alpha=shade_alpha, linewidth=0, color=col)

    # labels
    if x_label is not None:
        ax.set_xlabel(x_label, fontsize=label_fs)
    if y_label is not None:
        ax.set_ylabel(y_label, fontsize=label_fs)

    # grid & spines
    if show_grid:
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    else:
        ax.grid(False)

    if only_axes_spines:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # limits
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    # ticks
    if yearly_ticks:
        tick_every = max(int(tick_every), 1)
        if xlim is not None:
            start, end = xlim
            ax.set_xticks(np.arange(int(start), int(end) + 1, tick_every))
            ax.tick_params(axis="x", which="major", pad=6)

    # Tick appearance ✅ FIXED
    ax.tick_params(axis="both", labelsize=tick_fs, direction=tick_direction, length=3, width=0.8)

    rot = float(tick_rotation) if tick_rotation is not None else 0.0

    # If rotated and user uses left (or None), right-align so labels anchor on the tick
    if rot != 0 and (tick_alignment is None or tick_alignment.lower() == "left"):
        ha = "right"
    else:
        ha = tick_alignment.lower() if tick_alignment and tick_alignment.lower() in {"left", "center", "right"} else "center"

    for lab in ax.get_xticklabels():
        lab.set_rotation(rot)
        lab.set_ha(ha)
        lab.set_rotation_mode("anchor")

    # optional: tiny breathing room to reduce edge clipping in tight layouts
    ax.margins(x=0.01)

    # legend
    ax.legend(loc=legend_loc, frameon=False, prop={"size": legend_fs} if legend_fs else None)


def plot_valence_arousal_breadth_stacked(
    *,
    xlim=(1985, 2025),
    tick_every=2,
    figsize=(10.5, 10.5),
    save_path=None,
    dpi=300,
    show=True,
):
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=figsize, sharex=True)

    term_linestyles = {"schizophrenia": "-", "schizophrenic": "--"}
    term_rename = {"schizophrenia": "Schizophrenia", "schizophrenic": "Schizophrenic"}

    # 1) Valence (SE -> 95% CI via ±1.96*SE)
    plot_index_time_series_on_ax(
        axes[0],
        csv_path=[
            "output/SIB_trends/schizophrenia_annual_valence_indices.csv",
            "output/SIB_trends/schizophrenic_annual_valence_indices.csv",
        ],
        mean_col="avg_valence_index",
        se_col="se_valence_index",
        band="ci",
        ci_z=1.96,
        term_col="target",
        term_linestyles=term_linestyles,
        term_colors={"schizophrenia": "#2ca02c", "schizophrenic": "#1f7b2e"},
        term_rename=term_rename,
        y_label="Valence index",
        yearly_ticks=True,
        tick_every=tick_every,
        tick_alignment="left",
        tick_rotation=45,
        xlim=xlim,
        legend_loc="upper right",
        label_fs=12, tick_fs=10, legend_fs=11
    )

    # 2) Arousal (SE -> 95% CI via ±1.96*SE)
    plot_index_time_series_on_ax(
        axes[1],
        csv_path=[
            "output/SIB_trends/schizophrenia_annual_arousal_indices.csv",
            "output/SIB_trends/schizophrenic_annual_arousal_indices.csv",
        ],
        mean_col="avg_arousal_index",
        se_col="se_arousal_index",
        band="ci",
        ci_z=1.96,
        term_col="target",
        term_linestyles=term_linestyles,
        term_colors={"schizophrenia": "#d62728", "schizophrenic": "#b22222"},
        term_rename=term_rename,
        y_label="Arousal index",
        yearly_ticks=True,
        tick_every=tick_every,
        tick_alignment="left",
        tick_rotation=45,
        xlim=xlim,
        ylim=(4.15, 4.40),
        legend_loc="upper right",
        label_fs=12, tick_fs=10, legend_fs=11
    )

    # 3) Breadth (bootstrap CI bounds)
    plot_index_time_series_on_ax(
        axes[2],
        csv_path=[
            "output/SIB_trends/breadth_scores_schizophrenia_yearly_all_boot200_1985_2025.csv",
            "output/SIB_trends/breadth_scores_schizophrenic_yearly_all_boot200_1985_2025.csv",
        ],
        year_col="year",
        mean_col="cosine_dissim_mean",
        ci_lo_col="breadth_ci_lo",
        ci_hi_col="breadth_ci_hi",
        term_col="term",
        term_linestyles=term_linestyles,
        term_colors={"schizophrenia": "#1f77b4", "schizophrenic": "#3a6ea5"},
        term_rename=term_rename,
        x_label="Year",
        y_label="Breadth score",
        yearly_ticks=True,
        tick_every=tick_every,
        tick_alignment="left",
        tick_rotation=45,
        xlim=xlim,
        ylim=(0.18, 0.23),
        legend_loc="upper right",
        label_fs=12, tick_fs=10, legend_fs=11
    )

    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

        if save_path.suffix.lower() == ".pdf":
            fig.savefig(save_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
        if save_path.suffix.lower() == ".png":
            fig.savefig(save_path.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    plot_valence_arousal_breadth_stacked(
        xlim=(1985, 2025),
        tick_every=2,
        save_path="output/plots/valence_arousal_breadth_stacked.png",
    )