# plot_three_metrics_panels.py
# Supports:
#   layout="panels"  -> one axis per term, 3 metrics overlaid (old behavior)
#   layout="grid"    -> rows=metrics, cols=terms (new behavior)
#
# Backward compatible: existing calls without layout still work.

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# -----------------------------
# Helpers
# -----------------------------
def _norm_cols(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df

def _find_col(df, name):
    m = {c.lower(): c for c in df.columns}
    return m.get(name.lower())

def _load_long(csv_paths):
    if isinstance(csv_paths, (str, Path)):
        csv_paths = [csv_paths]
    frames = [_norm_cols(pd.read_csv(p)) for p in csv_paths]
    return pd.concat(frames, ignore_index=True)

def _prep_breadth(df_long):
    termc = _find_col(df_long, "term") or _find_col(df_long, "target") or "term"
    yearc = _find_col(df_long, "year") or "year"

    b = df_long[df_long["metric"].isin(["breadth_mean", "breadth_se"])].copy()
    if b.empty:
        return pd.DataFrame(columns=["term", "year", "breadth_mean", "breadth_se"])

    wide = (
        b.pivot_table(
            index=[termc, yearc],
            columns="metric",
            values="value",
            aggfunc="first"
        )
        .reset_index()
        .rename(columns={termc: "term", yearc: "year"})
        .sort_values(["term", "year"])
    )

    if "breadth_se" not in wide.columns:
        wide["breadth_se"] = pd.NA

    return wide[["term", "year", "breadth_mean", "breadth_se"]]

def _prep_pairwise(df_long, metric):
    termc = _find_col(df_long, "term") or _find_col(df_long, "target") or "term"
    y1 = _find_col(df_long, "year1") or "year1"
    y2 = _find_col(df_long, "year2") or "year2"

    m = df_long[df_long["metric"] == metric].copy()
    if m.empty:
        return pd.DataFrame(columns=["term", "year", metric])

    m[y1] = pd.to_numeric(m[y1], errors="coerce")
    m[y2] = pd.to_numeric(m[y2], errors="coerce")

    # midpoint year (works for interval-based metrics)
    m["year"] = (m[y1].fillna(m[y2]) + m[y2].fillna(m[y1])) / 2.0
    m = m.rename(columns={termc: "term"}).sort_values(["term", "year"])
    m = m[["term", "year", "value"]].rename(columns={"value": metric})
    return m

def _per_panel(v, term, default):
    if isinstance(v, dict):
        return v.get(term, default)
    return v if v is not None else default

def _apply_ticks(ax, *, xlim, yearly_ticks, tick_every, tick_rotation, tick_fs):
    ax.tick_params(labelsize=tick_fs)
    if yearly_ticks and xlim:
        start, end = int(xlim[0]), int(xlim[1])
        ax.set_xticks(list(range(start, end + 1, tick_every)))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(tick_rotation)

def _apply_style(ax, *, show_grid, only_axes_spines):
    if show_grid:
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    if only_axes_spines:
        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_visible(spine in ("left", "bottom"))


# -----------------------------
# Main plotting function
# -----------------------------
def plot_three_metrics_panels(
    csv_path_list,
    *,
    panel_terms=("schizophrenia", "schizophrenic"),
    term_rename=None,

    metric_colors=None,       # keys: "breadth","prt","apd"
    metric_linestyles=None,   # keys: "breadth","prt","apd"

    # Layout control
    layout="panels",          # "panels" (old behavior) | "grid" (new)
    orientation="vertical",   # for layout="panels": "vertical" or "horizontal"

    # Axis scaling control
    sharey=False,             # for layout="panels" only (matplotlib sharey arg)
    sharey_rows=False,        # for layout="grid": share y within each row across terms

    xlim=None,
    yearly_ticks=True,
    tick_every=2,
    tick_rotation=45,

    show_grid=False,
    only_axes_spines=True,

    # Labels/legend/fonts
    y_label="Index value",
    legend_pos="inside",              # for layout="panels": "inside" | "top" | "bottom" or dict per term
    legend_loc_inside="lower right",
    legend_ncol=3,

    label_fs=12,
    tick_fs=10,
    legend_fs=10,

    save_path=None
):
    term_rename = term_rename or {}
    metric_colors = metric_colors or {"breadth": "#1f77b4", "prt": "#d62728", "apd": "#2ca02c"}
    metric_linestyles = metric_linestyles or {"breadth": "-", "prt": "--", "apd": ":"}

    # Load + prep
    df_long = _load_long(csv_path_list)
    breadth = _prep_breadth(df_long)
    prt = _prep_pairwise(df_long, "prt")
    apd = _prep_pairwise(df_long, "lsc_apd")

    # -----------------------------
    # Layout = GRID (rows=metrics, cols=terms)
    # -----------------------------
    if layout == "grid":
        n_terms = len(panel_terms)
        nrows, ncols = 3, n_terms
        figsize = (5.6 * ncols, 3.0 * nrows)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=False)
        if n_terms == 1:
            # axes becomes (3,) in this case; normalize to (3,1)
            axes = np.array(axes).reshape(3, 1)

        # row-wise metrics spec: (key, title, dataframe, value_col_name, rename_map)
        metrics = [
            ("breadth", "Breadth", breadth, "breadth_mean", {"breadth_mean": "breadth"}),
            ("prt", "PRT", prt, "prt", {}),
            ("apd", "LSC-APD", apd, "lsc_apd", {"lsc_apd": "apd"}),
        ]

        for col, term in enumerate(panel_terms):
            term_title = term_rename.get(term, term.capitalize())

            for row, (mkey, mtitle, dfm, vcol, ren) in enumerate(metrics):
                ax = axes[row, col]
                sub = dfm[dfm["term"] == term].copy()
                if ren:
                    sub = sub.rename(columns=ren)

                # pick y series name after rename
                ycol = mkey if mkey in sub.columns else (list(ren.values())[0] if ren else vcol)

                if not sub.empty and ycol in sub.columns:
                    ax.plot(
                        sub["year"], sub[ycol],
                        color=metric_colors.get(mkey, "black"),
                        linestyle=metric_linestyles.get(mkey, "-"),
                        linewidth=2.2
                    )

                # Titles/labels
                if row == 0:
                    ax.set_title(term_title, fontsize=label_fs)
                if col == 0:
                    ax.set_ylabel(mtitle, fontsize=label_fs)

                if xlim:
                    ax.set_xlim(xlim)

                _apply_ticks(
                    ax,
                    xlim=xlim,
                    yearly_ticks=yearly_ticks,
                    tick_every=tick_every,
                    tick_rotation=tick_rotation,
                    tick_fs=tick_fs
                )
                _apply_style(ax, show_grid=show_grid, only_axes_spines=only_axes_spines)

        # Optionally share y-limits within each row (helps term-to-term comparison per metric)
        if sharey_rows:
            for row in range(nrows):
                ymins, ymaxs = [], []
                for col in range(ncols):
                    ax = axes[row, col]
                    ymin, ymax = ax.get_ylim()
                    ymins.append(ymin); ymaxs.append(ymax)
                lo, hi = min(ymins), max(ymaxs)
                for col in range(ncols):
                    axes[row, col].set_ylim(lo, hi)

        fig.supxlabel("Year", fontsize=label_fs)
        fig.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")

        plt.show()
        return

    # -----------------------------
    # Layout = PANELS (old behavior)
    # -----------------------------
    if orientation == "vertical":
        nrows, ncols = len(panel_terms), 1
        figsize = (9.6, 3.4 * len(panel_terms))
        sharey_arg = "row" if sharey else False
    else:
        nrows, ncols = 1, len(panel_terms)
        figsize = (11.5, 4.6)
        sharey_arg = "col" if sharey else False

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=sharey_arg, squeeze=True)
    axes = np.array(axes).reshape(-1)

    for ax, term in zip(axes, panel_terms):
        label = term_rename.get(term, term.capitalize())

        bt = breadth[breadth["term"] == term].rename(columns={"breadth_mean": "breadth"})
        pt = prt[prt["term"] == term]
        at = apd[apd["term"] == term].rename(columns={"lsc_apd": "apd"})

        if not bt.empty:
            ax.plot(
                bt["year"], bt["breadth"],
                color=metric_colors["breadth"], linestyle=metric_linestyles["breadth"],
                linewidth=2.2, label="Breadth"
            )
        if not pt.empty:
            ax.plot(
                pt["year"], pt["prt"],
                color=metric_colors["prt"], linestyle=metric_linestyles["prt"],
                linewidth=2.0, label="PRT"
            )
        if not at.empty:
            ax.plot(
                at["year"], at["apd"],
                color=metric_colors["apd"], linestyle=metric_linestyles["apd"],
                linewidth=2.0, label="LSC-APD"
            )

        ax.set_title(label, fontsize=label_fs)
        if xlim:
            ax.set_xlim(xlim)

        ax.set_ylabel(y_label, fontsize=label_fs)
        ax.set_xlabel("Year", fontsize=label_fs)

        _apply_ticks(
            ax,
            xlim=xlim,
            yearly_ticks=yearly_ticks,
            tick_every=tick_every,
            tick_rotation=tick_rotation,
            tick_fs=tick_fs
        )
        _apply_style(ax, show_grid=show_grid, only_axes_spines=only_axes_spines)

        # Per-panel legend placement
        pos = _per_panel(legend_pos, term, "inside")
        if pos == "top":
            ax.legend(
                loc="upper center", bbox_to_anchor=(0.5, 1.02),
                ncol=legend_ncol, fontsize=legend_fs, frameon=False
            )
        elif pos == "bottom":
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, -0.18),
                ncol=legend_ncol, fontsize=legend_fs, frameon=False
            )
        else:
            ax.legend(loc=legend_loc_inside, fontsize=legend_fs, frameon=False)

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
