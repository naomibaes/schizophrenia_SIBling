from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (ensures 3D is registered)


# -----------------------------
# IO helpers
# -----------------------------
def _read_series(
    csv_path: Union[str, Path],
    *,
    year_col: str,
    mean_col: str,
    term_col: Optional[str] = None,
    term_value: Optional[str] = None,
) -> pd.DataFrame:
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")

    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]

    if year_col not in df.columns or mean_col not in df.columns:
        raise KeyError(
            f"Expected columns '{year_col}' and '{mean_col}' in {p.name}. "
            f"Found: {list(df.columns)}"
        )

    if term_col and term_col in df.columns and term_value is not None:
        df = df[df[term_col].astype(str) == str(term_value)].copy()

    out = df[[year_col, mean_col]].copy()
    out[year_col] = pd.to_numeric(out[year_col], errors="coerce")
    out[mean_col] = pd.to_numeric(out[mean_col], errors="coerce")
    out = out.dropna(subset=[year_col, mean_col])

    out[year_col] = out[year_col].astype(int)

    # If duplicates per year exist, average them
    out = out.groupby(year_col, as_index=False)[mean_col].mean()
    return out.sort_values(year_col).reset_index(drop=True)


def _bin_fixed_width(
    df: pd.DataFrame,
    *,
    year_col: str,
    value_cols: List[str],
    bin_width: int = 5,
    anchor_year: int = 1985,
    min_years_per_bin: int = 1,
) -> pd.DataFrame:
    """
    Collapse yearly series into fixed-width bins labelled by their start year.

    Example (anchor_year=1985, bin_width=5):
      1985–1989 -> 1985
      1990–1994 -> 1990
      ...
      2025–2029 -> 2025 (partial bin if only 2025 present)

    min_years_per_bin:
      - 1 keeps partial end bins (e.g., 2025 only)
      - bin_width keeps only full bins
    """
    d = df.copy()
    y = d[year_col].astype(int)
    d["_bin_start"] = anchor_year + ((y - anchor_year) // bin_width) * bin_width

    agg = d.groupby("_bin_start", as_index=False)[value_cols].mean()
    counts = d.groupby("_bin_start").size().reset_index(name="n_years")
    agg = agg.merge(counts, on="_bin_start", how="left")

    agg = agg.rename(columns={"_bin_start": year_col})
    agg = agg[agg["n_years"] >= int(min_years_per_bin)].copy()
    return agg.sort_values(year_col).reset_index(drop=True)


def _ticks_every_n_years(years: np.ndarray, step: int = 5) -> List[int]:
    """
    Returns ticks every `step` years within [min(years), max(years)], but only keeps
    ticks that actually exist in `years` (important for binned/partial endpoints).
    Falls back to using all years if that would yield <2 ticks.
    """
    years = np.asarray(years, dtype=int)
    lo, hi = int(years.min()), int(years.max())
    ticks = list(range(lo, hi + 1, int(step)))
    present = set(years.tolist())
    ticks = [t for t in ticks if t in present]
    return ticks if len(ticks) >= 2 else years.tolist()


# -----------------------------
# Inputs
# -----------------------------
@dataclass
class SIBChangeSpaceYearlyInputs:
    # paths
    valence_csv: Union[str, Path]   # sentiment
    arousal_csv: Union[str, Path]   # intensity
    breadth_csv: Union[str, Path]   # breadth

    # columns
    year_col: str = "year"
    valence_mean_col: str = "avg_valence_index"
    arousal_mean_col: str = "avg_arousal_index"
    breadth_mean_col: str = "cosine_dissim_mean"

    # term filtering (optional)
    valence_term_col: Optional[str] = "target"
    arousal_term_col: Optional[str] = "target"
    breadth_term_col: Optional[str] = "term"
    term_value: Optional[str] = None


# -----------------------------
# Core computation (shared by plots)
# -----------------------------
def compute_sib_positions(
    *,
    inputs: SIBChangeSpaceYearlyInputs,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    diff_mode: str = "baseline_rel",  # {"baseline_abs","baseline_rel","prev_year"}
    baseline_rel_scale: float = 100.0,  # 100 => percent; 1 => raw ratio
    bin_width: Optional[int] = None,
    bin_anchor_year: int = 1985,
    min_years_per_bin: int = 1,
) -> pd.DataFrame:
    """
    Returns df_pos with columns: year, x (breadth), y (intensity), z (sentiment).

    Interpretation:
      - baseline_abs : Δ from baseline (native units)
      - baseline_rel : baseline-relative change, scaled by baseline_rel_scale
                       default is percent change: 100*(v - v0)/v0
      - prev_year    : cumulative sum of year-to-year differences (native units)

    Binning happens BEFORE computing change:
      - average raw breadth/intensity/sentiment within bins
      - compute change using first bin as baseline
    """
    df_s = _read_series(
        inputs.valence_csv,
        year_col=inputs.year_col,
        mean_col=inputs.valence_mean_col,
        term_col=inputs.valence_term_col,
        term_value=inputs.term_value,
    ).rename(columns={inputs.valence_mean_col: "sentiment"})

    df_i = _read_series(
        inputs.arousal_csv,
        year_col=inputs.year_col,
        mean_col=inputs.arousal_mean_col,
        term_col=inputs.arousal_term_col,
        term_value=inputs.term_value,
    ).rename(columns={inputs.arousal_mean_col: "intensity"})

    df_b = _read_series(
        inputs.breadth_csv,
        year_col=inputs.year_col,
        mean_col=inputs.breadth_mean_col,
        term_col=inputs.breadth_term_col,
        term_value=inputs.term_value,
    ).rename(columns={inputs.breadth_mean_col: "breadth"})

    df = (
        df_b.merge(df_i, on=inputs.year_col, how="inner")
            .merge(df_s, on=inputs.year_col, how="inner")
            .sort_values(inputs.year_col)
            .reset_index(drop=True)
    )

    if year_min is not None:
        df = df[df[inputs.year_col] >= int(year_min)]
    if year_max is not None:
        df = df[df[inputs.year_col] <= int(year_max)]
    df = df.sort_values(inputs.year_col).reset_index(drop=True)

    if bin_width is not None:
        df = _bin_fixed_width(
            df,
            year_col=inputs.year_col,
            value_cols=["breadth", "intensity", "sentiment"],
            bin_width=int(bin_width),
            anchor_year=int(bin_anchor_year),
            min_years_per_bin=int(min_years_per_bin),
        ).sort_values(inputs.year_col).reset_index(drop=True)

    if df.empty or df.shape[0] < 2:
        raise ValueError("Not enough overlapping points (need at least 2) after filtering/binning.")

    years = df[inputs.year_col].to_numpy(dtype=int)

    eps = 1e-12
    b0 = float(df["breadth"].iloc[0])
    i0 = float(df["intensity"].iloc[0])
    s0 = float(df["sentiment"].iloc[0])

    if diff_mode == "baseline_abs":
        x = (df["breadth"] - b0).to_numpy(dtype=float)
        y = (df["intensity"] - i0).to_numpy(dtype=float)
        z = (df["sentiment"] - s0).to_numpy(dtype=float)

    elif diff_mode == "baseline_rel":
        bden = b0 if abs(b0) > eps else eps
        iden = i0 if abs(i0) > eps else eps
        sden = s0 if abs(s0) > eps else eps

        scale = float(baseline_rel_scale)
        x = scale * ((df["breadth"] - b0) / bden).to_numpy(dtype=float)
        y = scale * ((df["intensity"] - i0) / iden).to_numpy(dtype=float)
        z = scale * ((df["sentiment"] - s0) / sden).to_numpy(dtype=float)

    elif diff_mode == "prev_year":
        dx = df["breadth"].diff().to_numpy(dtype=float)
        dy = df["intensity"].diff().to_numpy(dtype=float)
        dz = df["sentiment"].diff().to_numpy(dtype=float)
        dx[0] = 0.0
        dy[0] = 0.0
        dz[0] = 0.0
        x = np.cumsum(dx)
        y = np.cumsum(dy)
        z = np.cumsum(dz)

    else:
        raise ValueError("diff_mode must be one of {'baseline_abs','baseline_rel','prev_year'}")

    return pd.DataFrame({"year": years, "x": x, "y": y, "z": z})


def _change_unit_label(diff_mode: str, baseline_rel_scale: float) -> str:
    if diff_mode == "baseline_rel":
        if abs(float(baseline_rel_scale) - 100.0) < 1e-9:
            return "%Δ"
        return ""
    if diff_mode == "baseline_abs":
        return "Δ"
    return "cum. Δ"


# -----------------------------
# Blob helpers (rolling ellipsoids)
# -----------------------------
def _plot_cov_ellipsoid(
    ax,
    mean_xyz: np.ndarray,
    cov_xyz: np.ndarray,
    *,
    n_std: float = 2.0,
    n_u: int = 26,
    n_v: int = 14,
    alpha: float = 0.10,
):
    mean_xyz = np.asarray(mean_xyz, dtype=float).reshape(3)
    cov_xyz = np.asarray(cov_xyz, dtype=float).reshape(3, 3)

    vals, vecs = np.linalg.eigh(cov_xyz)
    vals = np.maximum(vals, 1e-12)
    radii = n_std * np.sqrt(vals)

    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    uu, vv = np.meshgrid(u, v)

    xs = np.cos(uu) * np.sin(vv)
    ys = np.sin(uu) * np.sin(vv)
    zs = np.cos(vv)

    sphere = np.stack([xs, ys, zs], axis=0).reshape(3, -1)
    ell = (vecs @ (radii[:, None] * sphere)).reshape(3, n_v, n_u)

    X = ell[0] + mean_xyz[0]
    Y = ell[1] + mean_xyz[1]
    Z = ell[2] + mean_xyz[2]

    ax.plot_surface(X, Y, Z, linewidth=0, shade=False, alpha=float(alpha))


def _add_rolling_blob(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    window: int = 9,
    every: int = 5,
    n_std: float = 2.0,
    alpha: float = 0.10,
):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    n = len(x)
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    half = w // 2
    step = max(1, int(every))

    for i in range(0, n, step):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        pts = np.vstack([x[lo:hi], y[lo:hi], z[lo:hi]]).T
        if pts.shape[0] < 4:
            continue

        mean = pts.mean(axis=0)
        cov = np.cov(pts, rowvar=False)
        _plot_cov_ellipsoid(ax, mean, cov, n_std=float(n_std), alpha=float(alpha))


def _style_colorbar_year_ticks(cbar, years, *, step=5, rotation=45, pad=14):
    ticks = _ticks_every_n_years(years, step=step)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([str(t) for t in ticks])

    cbar.ax.tick_params(axis="x", pad=pad)

    labels = cbar.ax.get_xticklabels()
    for i, t in enumerate(labels):
        t.set_rotation(rotation)
        t.set_va("top")
        t.set_rotation_mode("anchor")

        # key: keep end labels inside the bar/figure
        if i == 0:
            t.set_ha("left")
        elif i == len(labels) - 1:
            t.set_ha("right")
        else:
            t.set_ha("center")
        
# -----------------------------
# Trend panel (LEFT traces + RIGHT 3D)
# -----------------------------
def plot_sib_trend_panel(
    *,
    term: str,
    inputs: SIBChangeSpaceYearlyInputs,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    diff_mode: str = "baseline_rel",
    baseline_rel_scale: float = 100.0,

    # binning
    bin_width: Optional[int] = None,
    bin_anchor_year: int = 1985,
    min_years_per_bin: int = 1,

    # layout
    figsize: Tuple[float, float] = (10.6, 4.2),
    dpi: int = 300,
    width_ratios: Tuple[float, float] = (1.00, 1.18),
    grid_wspace: float = 0.0,
    grid_hspace: float = 0.004,
    margins: Tuple[float, float, float, float] = (0.095, 0.19, 0.985, 0.97),  # L,B,R,T
    pack_gap: float = 0.006,

    # CHANGED: give more right-side room for the Sentiment label
    right_gutter: float = 0.085,  # was 0.055

    # 3D view
    proj_type: str = "ortho",
    view_elev: float = 18.0,
    view_azim: float = -55.0,

    # color-by-time (3D points)
    cmap: str = "viridis",
    show_colorbar: bool = True,
    colorbar_pad: float = 0.032,
    colorbar_fraction: float = 0.040,

    # optional blob
    plot_blob: bool = False,
    blob_window: int = 9,
    blob_every: int = 5,
    blob_n_std: float = 2.0,
    blob_alpha: float = 0.10,

    # cosmetics
    left_line_lw: float = 1.8,
    traj_line_lw: float = 2.4,
    point_size: float = 55.0,
    tick_fs: int = 9,
    label_fs: int = 10,
    ylabel_pad: float = 3.0,

    breadth_color: str = "#1f77b4",
    intensity_color: str = "#d62728",
    term_colors: Optional[Dict[str, str]] = None,
    sentiment_fallback: str = "#2ca02c",

    xtick_rotation: float = 45.0,
    xtick_ha: str = "right",
    xtick_pad: float = 4.0,

    sentiment_yticks: Optional[List[float]] = None,
    intensity_yticks: Optional[List[float]] = None,
    breadth_yticks: Optional[List[float]] = None,
    y_nbins: int = 4,

    show_zero_line: bool = True,
    zero_line_alpha: float = 0.25,
    zero_line_lw: float = 1.0,

    # robust z-label on the right
    use_text2d_zlabel: bool = True,
    zlabel_side: str = "right",

    # CHANGED: push label slightly further to the right
    zlabel_xy: Tuple[float, float] = (0.08, 0.55),  # was (0.06, 0.55)

    hide_3d_cube: bool = False,

    save_path: Optional[Union[str, Path]] = None,
    save_pad_inches: float = 0.18,
    show: bool = True,
) -> pd.DataFrame:
    df_pos = compute_sib_positions(
        inputs=inputs,
        year_min=year_min,
        year_max=year_max,
        diff_mode=diff_mode,
        baseline_rel_scale=baseline_rel_scale,
        bin_width=bin_width,
        bin_anchor_year=bin_anchor_year,
        min_years_per_bin=min_years_per_bin,
    )

    years = df_pos["year"].to_numpy(dtype=int)
    x = df_pos["x"].to_numpy(float)  # Breadth
    y = df_pos["y"].to_numpy(float)  # Intensity
    z = df_pos["z"].to_numpy(float)  # Sentiment

    if term_colors is None:
        term_colors = {}
    sentiment_color = term_colors.get(term, sentiment_fallback)

    unit = _change_unit_label(diff_mode, baseline_rel_scale)

    norm = Normalize(vmin=float(years.min()), vmax=float(years.max()))
    cmap_obj = plt.get_cmap(cmap)
    colors = cmap_obj(norm(years.astype(float)))

    fig = plt.figure(figsize=figsize, dpi=dpi)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        width_ratios=list(width_ratios),
        wspace=float(grid_wspace),
        hspace=float(grid_hspace),
    )

    # left: stacked traces
    ax_z = fig.add_subplot(gs[0, 0])
    ax_y = fig.add_subplot(gs[1, 0], sharex=ax_z)
    ax_x = fig.add_subplot(gs[2, 0], sharex=ax_z)

    ax_z.plot(years, z, linewidth=left_line_lw, color=sentiment_color)
    ax_y.plot(years, y, linewidth=left_line_lw, color=intensity_color)
    ax_x.plot(years, x, linewidth=left_line_lw, color=breadth_color)

    ax_z.set_ylabel(f"Sentiment ({unit})", fontsize=label_fs, labelpad=ylabel_pad)
    ax_y.set_ylabel(f"Intensity ({unit})", fontsize=label_fs, labelpad=ylabel_pad)
    ax_x.set_ylabel(f"Breadth ({unit})", fontsize=label_fs, labelpad=ylabel_pad)
    ax_x.set_xlabel("Year", fontsize=label_fs)

    if show_zero_line:
        for a in (ax_z, ax_y, ax_x):
            a.axhline(0.0, linewidth=zero_line_lw, alpha=zero_line_alpha)

    def _nice_y(ax, yticks):
        if yticks is not None:
            ax.set_yticks(yticks)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=int(y_nbins)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))

    _nice_y(ax_z, sentiment_yticks)
    _nice_y(ax_y, intensity_yticks)
    _nice_y(ax_x, breadth_yticks)

    # -----------------------------
    # CHANGED: 5-year x-axis ticks (reflect actual years)
    # -----------------------------
    xticks = _ticks_every_n_years(years, step=5)
    ax_x.set_xticks(xticks)
    ax_x.set_xticklabels([str(t) for t in xticks])

    for lbl in ax_x.get_xticklabels():
        lbl.set_rotation(float(xtick_rotation))
        lbl.set_ha(str(xtick_ha))
        lbl.set_rotation_mode("anchor")
    ax_x.tick_params(axis="x", pad=float(xtick_pad))

    plt.setp(ax_z.get_xticklabels(), visible=False)
    plt.setp(ax_y.get_xticklabels(), visible=False)

    for a in (ax_z, ax_y, ax_x):
        a.tick_params(labelsize=tick_fs)
        a.margins(x=0.01)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    # right: 3D trajectory
    ax3d = fig.add_subplot(gs[:, 1], projection="3d")
    if hasattr(ax3d, "set_proj_type"):
        ax3d.set_proj_type(proj_type)
    ax3d.view_init(elev=view_elev, azim=view_azim)

    if plot_blob:
        _add_rolling_blob(
            ax3d, x, y, z,
            window=blob_window,
            every=blob_every,
            n_std=blob_n_std,
            alpha=blob_alpha,
        )

    ax3d.plot(x, y, z, linewidth=traj_line_lw, alpha=0.95)
    ax3d.scatter(
        x, y, z,
        s=point_size,
        c=colors,
        edgecolors="none",
        depthshade=False,
        alpha=0.95,
    )

    ax3d.set_xlabel(f"Breadth ({unit})", fontsize=label_fs, labelpad=0)
    ax3d.set_ylabel(f"Intensity ({unit})", fontsize=label_fs, labelpad=0)

    # z-label: robust placement (no clipping)
    zlbl_artist = None
    if use_text2d_zlabel:
        ax3d.set_zlabel("")  # disable native zlabel

        offset, yfrac = float(zlabel_xy[0]), float(zlabel_xy[1])
        side = str(zlabel_side).lower().strip()

        if side == "left":
            xfrac = -abs(offset)
            ha = "right"
        else:
            xfrac = 1.0 + abs(offset)
            ha = "left"

        zlbl_artist = ax3d.text2D(
            xfrac, yfrac, f"Sentiment ({unit})",
            transform=ax3d.transAxes,
            rotation=90,
            va="center",
            ha=ha,
            fontsize=label_fs,
            clip_on=False,
        )
    else:
        ax3d.set_zlabel(f"Sentiment ({unit})", fontsize=label_fs, labelpad=6)

    ax3d.tick_params(labelsize=tick_fs, pad=0)
    ax3d.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax3d.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax3d.zaxis.set_major_locator(MaxNLocator(nbins=4))

    if hide_3d_cube:
        ax3d.grid(False)
        for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            try:
                axis.pane.fill = False
                axis.pane.set_edgecolor((1, 1, 1, 0))
            except Exception:
                pass

    # colorbar
    cbar = None
    if show_colorbar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(
            sm, ax=ax3d, orientation="horizontal",
            pad=float(colorbar_pad),
            fraction=float(colorbar_fraction),
        )
        cbar.set_label("Year", fontsize=label_fs)
        cbar.ax.tick_params(labelsize=tick_fs)

        # -----------------------------
        # CHANGED: 5-year ticks on the colorbar
        # -----------------------------
        cb_ticks = _ticks_every_n_years(years, step=5)
        cbar.set_ticks(cb_ticks)
        cbar.set_ticklabels([str(t) for t in cb_ticks])
        # push RH colorbar tick labels lower (more space from the bar)
        cbar.ax.tick_params(axis="x", pad=14)   # try 8–14

        # rotate + align; keep the end labels inside the bar
        ticklabels = cbar.ax.get_xticklabels()
        for i, t in enumerate(ticklabels):
            t.set_rotation(45)
            t.set_va("top")
            t.set_rotation_mode("anchor")

    if i == 0:
        t.set_ha("left")        # first label grows rightwards
    elif i == len(ticklabels) - 1:
        t.set_ha("right")       # last label grows leftwards (prevents spill)
    else:
        t.set_ha("center")      # middle labels sit centered on ticks

    # margins
    left, bottom, right, top = margins
    fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top)

    # -----------------------------
    # CHANGED: align LH y-axis labels
    # -----------------------------
    fig.align_ylabels([ax_z, ax_y, ax_x])

    # pack 3D panel tightly against left column
    x1_leftcol = max(ax.get_position().x1 for ax in (ax_z, ax_y, ax_x))

    pos3 = ax3d.get_position()
    target_x0 = x1_leftcol + float(pack_gap)
    right_edge = pos3.x1 - float(right_gutter)
    new_w = right_edge - target_x0

    if new_w > 0.06:
        ax3d.set_position([target_x0, pos3.y0, new_w, pos3.height])
        if cbar is not None:
            cbpos = cbar.ax.get_position()
            cbar.ax.set_position([target_x0, cbpos.y0, new_w, cbpos.height])

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        save_kwargs = dict(dpi=dpi, bbox_inches="tight", pad_inches=float(save_pad_inches))
        if zlbl_artist is not None:
            save_kwargs["bbox_extra_artists"] = [zlbl_artist]

        fig.savefig(save_path, **save_kwargs)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return df_pos


# -----------------------------
# 3D-only trajectory
# -----------------------------
def plot_sib_trajectory_3d(
    *,
    term: str,
    inputs: SIBChangeSpaceYearlyInputs,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    diff_mode: str = "baseline_rel",
    baseline_rel_scale: float = 100.0,

    bin_width: Optional[int] = None,
    bin_anchor_year: int = 1985,
    min_years_per_bin: int = 1,

    show_points: bool = True,
    point_size: int = 80,
    line_lw: float = 2.6,

    add_segment_arrows: bool = False,
    arrow_lw: float = 1.8,
    arrow_alpha: float = 0.85,
    arrow_length_ratio: float = 0.18,

    plot_blob: bool = False,
    blob_window: int = 9,
    blob_every: int = 5,
    blob_n_std: float = 2.0,
    blob_alpha: float = 0.10,

    annotate_points: bool = False,
    annotate_every: int = 5,
    label_fs: int = 10,

    proj_type: str = "ortho",
    view_elev: float = 18.0,
    view_azim: float = -55.0,

    zoom_to_data: bool = True,
    zoom_pad: float = 0.20,
    include_origin_in_zoom: bool = True,
    equal_aspect: bool = True,

    show_axes_through_origin: bool = False,
    axis_lw: float = 2.4,
    tick_fs: int = 10,

    cmap: str = "viridis",
    show_colorbar: bool = True,

    figsize: Tuple[float, float] = (6.6, 5.2),
    dpi: int = 300,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    return_meta: bool = False,
):
    df_pos = compute_sib_positions(
        inputs=inputs,
        year_min=year_min,
        year_max=year_max,
        diff_mode=diff_mode,
        baseline_rel_scale=baseline_rel_scale,
        bin_width=bin_width,
        bin_anchor_year=bin_anchor_year,
        min_years_per_bin=min_years_per_bin,
    )

    years = df_pos["year"].to_numpy(dtype=int)
    x = df_pos["x"].to_numpy(float)
    y = df_pos["y"].to_numpy(float)
    z = df_pos["z"].to_numpy(float)

    unit = _change_unit_label(diff_mode, baseline_rel_scale)

    norm = Normalize(vmin=float(years.min()), vmax=float(years.max()))
    cmap_obj = plt.get_cmap(cmap)
    colors = cmap_obj(norm(years.astype(float)))

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")

    if hasattr(ax, "set_proj_type"):
        ax.set_proj_type(proj_type)
    ax.view_init(elev=view_elev, azim=view_azim)

    # zoom/limits
    if zoom_to_data:
        xs = x.copy()
        ys = y.copy()
        zs = z.copy()
        if include_origin_in_zoom:
            xs = np.concatenate([xs, [0.0]])
            ys = np.concatenate([ys, [0.0]])
            zs = np.concatenate([zs, [0.0]])

        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        zmin, zmax = float(zs.min()), float(zs.max())

        xr = max(xmax - xmin, 1e-9)
        yr = max(ymax - ymin, 1e-9)
        zr = max(zmax - zmin, 1e-9)
        maxr = max(xr, yr, zr)

        pad = float(zoom_pad) * maxr
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)

        if equal_aspect:
            ax.set_xlim(cx - 0.5 * maxr - pad, cx + 0.5 * maxr + pad)
            ax.set_ylim(cy - 0.5 * maxr - pad, cy + 0.5 * maxr + pad)
            ax.set_zlim(cz - 0.5 * maxr - pad, cz + 0.5 * maxr + pad)
            if hasattr(ax, "set_box_aspect"):
                ax.set_box_aspect((1.0, 1.0, 1.0))
        else:
            ax.set_xlim(xmin - pad, xmax + pad)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.set_zlim(zmin - pad, zmax + pad)
            if hasattr(ax, "set_box_aspect"):
                ax.set_box_aspect((xr + 2 * pad, yr + 2 * pad, zr + 2 * pad))

    if show_axes_through_origin:
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        zlim = ax.get_zlim()
        ax.plot([xlim[0], xlim[1]], [0, 0], [0, 0], linewidth=axis_lw, alpha=0.35)
        ax.plot([0, 0], [ylim[0], ylim[1]], [0, 0], linewidth=axis_lw, alpha=0.35)
        ax.plot([0, 0], [0, 0], [zlim[0], zlim[1]], linewidth=axis_lw, alpha=0.35)

    if plot_blob:
        _add_rolling_blob(
            ax, x, y, z,
            window=blob_window,
            every=blob_every,
            n_std=blob_n_std,
            alpha=blob_alpha,
        )

    ax.plot(x, y, z, linewidth=line_lw, alpha=0.95)

    if show_points:
        ax.scatter(x, y, z, s=point_size, c=colors, edgecolors="none", depthshade=True)

    if add_segment_arrows and len(x) >= 2:
        dx = np.diff(x)
        dy = np.diff(y)
        dz = np.diff(z)
        ax.quiver(
            x[:-1], y[:-1], z[:-1],
            dx, dy, dz,
            color=colors[:-1],
            linewidth=arrow_lw,
            alpha=arrow_alpha,
            arrow_length_ratio=arrow_length_ratio,
            normalize=False,
        )

    if annotate_points:
        every = max(int(annotate_every), 1)
        for idx in range(0, len(years), every):
            ax.text(x[idx], y[idx], z[idx], f"  {years[idx]}", fontsize=label_fs)

    ax.set_xlabel(f"Breadth ({unit})", fontsize=label_fs, labelpad=10)
    ax.set_ylabel(f"Intensity ({unit})", fontsize=label_fs, labelpad=10)
    ax.set_zlabel(f"Sentiment ({unit})", fontsize=label_fs, labelpad=10)

    ax.tick_params(axis="both", labelsize=tick_fs)

    if show_colorbar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", pad=0.10, fraction=0.06)
        cbar.set_label("Year", fontsize=label_fs)
        cbar.ax.tick_params(labelsize=label_fs)

        # CHANGED: 5-year ticks on the colorbar here too
        cb_ticks = _ticks_every_n_years(years, step=5)
        cbar.set_ticks(cb_ticks)
        cbar.set_ticklabels([str(t) for t in cb_ticks])

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.45)

    if show:
        plt.show()
    else:
        plt.close(fig)

    meta: Dict[str, Any] = {
        "xlim": ax.get_xlim(),
        "ylim": ax.get_ylim(),
        "zlim": ax.get_zlim(),
        "baseline_year": int(years[0]),
        "end_year": int(years[-1]),
        "diff_mode": diff_mode,
        "baseline_rel_scale": float(baseline_rel_scale),
        "binning": {
            "bin_width": bin_width,
            "bin_anchor_year": int(bin_anchor_year),
            "min_years_per_bin": int(min_years_per_bin),
        },
        "plot_blob": bool(plot_blob),
    }

    if return_meta:
        return df_pos, meta
    return df_pos


if __name__ == "__main__":
    # Example usage
    inputs = SIBChangeSpaceYearlyInputs(
        valence_csv="path/to/valence_yearly.csv",
        arousal_csv="path/to/arousal_yearly.csv",
        breadth_csv="path/to/breadth_yearly.csv",
        term_value="schizophrenia",
    )

    plot_sib_trend_panel(
        term="schizophrenia",
        inputs=inputs,
        year_min=1985,
        year_max=2025,
        diff_mode="baseline_rel",
        baseline_rel_scale=100.0,
        bin_width=5,
        bin_anchor_year=1985,
        min_years_per_bin=1,
        save_path="output/plots/schizophrenia_sib_trend_panel_bin5.png",
        show=True,
    )

    plot_sib_trajectory_3d(
        term="schizophrenia",
        inputs=inputs,
        year_min=1985,
        year_max=2025,
        diff_mode="baseline_rel",
        baseline_rel_scale=100.0,
        bin_width=5,
        bin_anchor_year=1985,
        min_years_per_bin=1,
        plot_blob=True,
        view_elev=26,
        view_azim=-120,
        save_path="output/plots/schizophrenia_sib_trajectory_bin5.png",
        show=True,
    )