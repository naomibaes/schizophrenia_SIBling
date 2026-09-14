# plot_index_time_series.py
# Plots time series (mean ± SE) for one or multiple CSVs.
# Supports files without a term column, optional SE, per-term colors/linestyles,
# yearly tick spacing, axis-limit control, font sizes, percent scaling,
# configurable figure size, and vector/PDF output.
#
# NOTE (use case): Works for
# "annual articles containing target / total articles in that year"
# where the input column (e.g., 'proportion') is a raw proportion (0..1).
# Set y_as_percent=True to render the y-axis as percentages.

from pathlib import Path
from typing import Dict, Optional, Union, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def plot_index_time_series(
    csv_path: Union[str, List[str]],
    mean_col: str,
    se_col: Optional[str] = None,                     # None/"" disables shading
    year_col: str = "year",
    term_col: Optional[str] = None,                   # if missing, use term_values
    term_values: Optional[List[str]] = None,          # labels aligned with csv_path

    # styling
    index_color: Optional[str] = "C0",                # fallback if no per-term colors
    term_linestyles: Optional[Dict[str, str]] = None,
    term_colors: Optional[Dict[str, str]] = None,
    term_rename: Optional[Dict[str, str]] = None,
    line_width: float = 2.8,
    shade_alpha: float = 0.18,
    legend_loc: str = "best",

    # labels, figure, save
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    legend_suffix: str = "",
    figsize: Tuple[float, float] = (3.5, 2.5),
    save_path: Optional[str] = None,
    dpi: int = 300,

    # axes & ticks
    yearly_ticks: bool = False,
    tick_every: int = 1,
    tick_alignment: str = "left",
    tick_rotation: float = 45.0,
    tick_direction: str = "out",
    show_grid: bool = False,
    only_axes_spines: bool = True,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,

    # font sizes
    title_fs: Optional[float] = None,
    label_fs: Optional[float] = None,
    tick_fs: Optional[float] = None,
    legend_fs: Optional[float] = None,

    # percent rendering
    y_as_percent: bool = False,
):
    """
    Plot mean ± SE over years.

    Accepts one CSV or a list of CSVs. If multiple files are given,
    they are concatenated and plotted together
    (e.g., schizophrenia + schizophrenic).

    Works for datasets with:
      - a term column ('term' or 'target'), OR
      - no term column (provide `term_values` aligned with `csv_path`,
        or it falls back to filename stems).

    Typical use case:
      - annual articles containing target / total articles in that year,
        stored as a raw proportion in [0,1].
        Set `y_as_percent=True` to display the y-axis as percentages.

    Parameters
    ----------
    figsize : tuple
        Figure size in inches. For a single-column ICWSM figure,
        something around (3.5, 2.5) is usually appropriate.
    """

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    paths = [csv_path] if isinstance(csv_path, str) else list(csv_path)

    frames = []

    for i, p in enumerate(paths):
        p = Path(p)

        if not p.exists():
            raise FileNotFoundError(f"CSV not found: {p}")

        dfp = pd.read_csv(p)
        dfp.columns = [c.strip() for c in dfp.columns]

        # If no usable term_col, inject one from term_values
        # or fall back to filename stem.
        if term_col is None or term_col not in dfp.columns:
            injected = (
                term_values[i]
                if term_values and i < len(term_values)
                else p.stem
            )
            dfp["_injected_term"] = injected

        frames.append(dfp)

    if not frames:
        raise ValueError("No data loaded.")

    df = pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------
    # Resolve term column
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------
    for c in [mean_col, year_col, term_column]:
        if c not in df.columns:
            raise KeyError(
                f"Expected column '{c}' not found. "
                f"Available columns: {list(df.columns)}"
            )

    has_se = bool(se_col) and se_col in df.columns

    # ------------------------------------------------------------------
    # Convert relevant columns to numeric
    # ------------------------------------------------------------------
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    df[mean_col] = pd.to_numeric(df[mean_col], errors="coerce")

    if has_se:
        df[se_col] = pd.to_numeric(df[se_col], errors="coerce")

    # ------------------------------------------------------------------
    # Percent scaling
    # ------------------------------------------------------------------
    if y_as_percent:
        df[mean_col] = df[mean_col] * 100.0

        if has_se:
            df[se_col] = df[se_col] * 100.0

        if ylim is not None:
            ylim = (
                ylim[0] * 100.0,
                ylim[1] * 100.0,
            )

    # ------------------------------------------------------------------
    # Preserve original term labels for style/color lookup
    # ------------------------------------------------------------------
    df["_orig_term_for_style"] = df[term_column].astype(str)
    df["_orig_term_for_color"] = df[term_column].astype(str)

    # Rename only for display/legend
    if term_rename:
        df[term_column] = df[term_column].replace(term_rename)

    # ------------------------------------------------------------------
    # Linestyles
    # ------------------------------------------------------------------
    if term_linestyles:
        style_map = {
            str(k).lower(): v
            for k, v in term_linestyles.items()
        }

    else:
        styles_cycle = ["-", "--", "-.", ":"]
        uniq = list(df["_orig_term_for_style"].astype(str).unique())

        style_map = {
            t.lower(): styles_cycle[i % len(styles_cycle)]
            for i, t in enumerate(uniq)
        }

    # ------------------------------------------------------------------
    # Colors
    # ------------------------------------------------------------------
    color_map: Dict[str, str] = {}

    if term_colors:
        for k, v in term_colors.items():
            color_map[str(k).lower()] = v

    # ------------------------------------------------------------------
    # Create figure
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    legend_terms = list(df[term_column].dropna().unique())

    default_palette = (
        plt.rcParams["axes.prop_cycle"]
        .by_key()
        .get("color", ["C0", "C1", "C2", "C3"])
    )

    # ------------------------------------------------------------------
    # Plot each series
    # ------------------------------------------------------------------
    for i, displayed_term in enumerate(legend_terms):

        dft = (
            df[df[term_column] == displayed_term]
            .copy()
            .sort_values(year_col)
        )

        years = (
            pd.to_numeric(dft[year_col], errors="coerce")
            .to_numpy()
        )

        mean = (
            pd.to_numeric(dft[mean_col], errors="coerce")
            .to_numpy()
        )

        se = (
            pd.to_numeric(dft[se_col], errors="coerce").to_numpy()
            if has_se
            else None
        )

        # Remove rows with invalid year/mean
        mask = ~(np.isnan(years) | np.isnan(mean))

        years = years[mask].astype(int)
        mean = mean[mask]

        if has_se:
            se = se[mask]

        # Line style lookup
        orig_key = str(
            dft["_orig_term_for_style"].iloc[0]
        ).lower()

        ls = style_map.get(orig_key, "-")

        # Color lookup
        orig_color_key = str(
            dft["_orig_term_for_color"].iloc[0]
        ).lower()

        disp_color_key = str(displayed_term).lower()

        col = (
            color_map.get(orig_color_key)
            or color_map.get(disp_color_key)
            or (
                index_color
                if index_color is not None
                else default_palette[i % len(default_palette)]
            )
        )

        # Main line
        ax.plot(
            years,
            mean,
            linestyle=ls,
            linewidth=line_width,
            color=col,
            label=f"{displayed_term}{legend_suffix}",
        )

        # SE band
        if has_se and se is not None:
            ax.fill_between(
                years,
                mean - se,
                mean + se,
                alpha=shade_alpha,
                linewidth=0,
                color=col,
            )

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------
    ax.set_xlabel(
        x_label if x_label is not None else "Year",
        fontsize=label_fs,
    )

    ax.set_ylabel(
        y_label
        if y_label is not None
        else mean_col.replace("_", " "),
        fontsize=label_fs,
    )

    # ------------------------------------------------------------------
    # Percent y-axis formatter
    # ------------------------------------------------------------------
    if y_as_percent:
        ax.yaxis.set_major_formatter(
            mticker.PercentFormatter(
                xmax=100.0,
                decimals=2,
            )
        )

    # ------------------------------------------------------------------
    # Grid & spines
    # ------------------------------------------------------------------
    if show_grid:
        ax.grid(
            True,
            linestyle=":",
            linewidth=0.6,
            alpha=0.7,
        )

    else:
        ax.grid(False)
        ax.xaxis.grid(False, which="both")
        ax.yaxis.grid(False, which="both")

    if only_axes_spines:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.spines["left"].set_visible(True)
        ax.spines["bottom"].set_visible(True)

        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_linewidth(1.0)

    # ------------------------------------------------------------------
    # Axis limits
    # ------------------------------------------------------------------
    if xlim is not None:
        ax.set_xlim(*xlim)

    if ylim is not None:
        ax.set_ylim(*ylim)

    # ------------------------------------------------------------------
    # X-axis ticks
    # ------------------------------------------------------------------
    if yearly_ticks:

        tick_every = max(int(tick_every), 1)

        all_years = (
            pd.to_numeric(df[year_col], errors="coerce")
            .dropna()
            .astype(int)
        )

        if xlim is not None:
            start, end = xlim

        elif len(all_years):
            start, end = (
                all_years.min(),
                all_years.max(),
            )

        else:
            start = end = None

        if start is not None and end is not None:

            start_i = int(np.floor(start))
            end_i = int(np.ceil(end))

            ax.set_xticks(
                np.arange(
                    start_i,
                    end_i + 1,
                    tick_every,
                )
            )

            ax.set_xlim(start, end)

            ax.tick_params(
                axis="x",
                which="major",
                pad=4,
            )

    # ------------------------------------------------------------------
    # Tick appearance
    # ------------------------------------------------------------------
    ax.tick_params(
        axis="both",
        labelsize=tick_fs,
        direction=tick_direction,
        length=3,
        width=0.8,
    )

    rot = (
        float(tick_rotation)
        if tick_rotation is not None
        else 0.0
    )

    # If labels are rotated and alignment is left/None,
    # right-align them to the tick.
    if (
        rot != 0
        and (
            tick_alignment is None
            or tick_alignment.lower() == "left"
        )
    ):
        ha = "right"

    else:
        ha = (
            tick_alignment.lower()
            if (
                tick_alignment
                and tick_alignment.lower()
                in {"left", "center", "right"}
            )
            else "center"
        )

    for lab in ax.get_xticklabels():
        lab.set_rotation(rot)
        lab.set_ha(ha)
        lab.set_rotation_mode("anchor")

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------
    ax.legend(
        loc=legend_loc,
        frameon=False,
        prop={"size": legend_fs}
        if legend_fs
        else None,
    )

    # ------------------------------------------------------------------
    # Title
    # ------------------------------------------------------------------
    if title is None:
        title = (
            f"{mean_col} ± {se_col}"
            if has_se
            else f"{mean_col}"
        )

    ax.set_title(
        title,
        fontsize=title_fs,
    )

    # ------------------------------------------------------------------
    # Layout and save
    # ------------------------------------------------------------------
    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
        )

    plt.show()