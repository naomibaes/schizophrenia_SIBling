from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse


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
    return out.sort_values(year_col)


@dataclass
class SIBChangeSpaceYearlyInputs:
    valence_csv: Union[str, Path]
    arousal_csv: Union[str, Path]
    breadth_csv: Union[str, Path]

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
# Math helpers
# -----------------------------
def _compute_positions(
    df: pd.DataFrame,
    year_col: str,
    *,
    diff_mode: str = "baseline_rel",
) -> pd.DataFrame:
    """Return df_pos with columns year,x,y,z (Breadth,Intensity,Sentiment positions)."""
    df = df.sort_values(year_col).reset_index(drop=True)
    eps = 1e-12
    b0, i0, s0 = float(df["breadth"].iloc[0]), float(df["intensity"].iloc[0]), float(df["sentiment"].iloc[0])

    if diff_mode == "baseline_abs":
        x = (df["breadth"] - b0).to_numpy(float)
        y = (df["intensity"] - i0).to_numpy(float)
        z = (df["sentiment"] - s0).to_numpy(float)

    elif diff_mode == "baseline_rel":
        bden = b0 if abs(b0) > eps else eps
        iden = i0 if abs(i0) > eps else eps
        sden = s0 if abs(s0) > eps else eps
        x = ((df["breadth"] - b0) / bden).to_numpy(float)
        y = ((df["intensity"] - i0) / iden).to_numpy(float)
        z = ((df["sentiment"] - s0) / sden).to_numpy(float)

    elif diff_mode == "prev_year":
        dx = df["breadth"].diff().to_numpy(float)
        dy = df["intensity"].diff().to_numpy(float)
        dz = df["sentiment"].diff().to_numpy(float)
        dx[0] = 0.0
        dy[0] = 0.0
        dz[0] = 0.0
        x = np.cumsum(dx)
        y = np.cumsum(dy)
        z = np.cumsum(dz)

    else:
        raise ValueError("diff_mode must be one of {'baseline_abs','baseline_rel','prev_year'}")

    years = df[year_col].to_numpy(int)
    return pd.DataFrame({"year": years, "x": x, "y": y, "z": z})


def _maybe_bin_years(df_pos: pd.DataFrame, bin_width: Optional[int]) -> pd.DataFrame:
    """Optionally reduce jitter by binning into e.g. 5-year bins."""
    if not bin_width:
        return df_pos
    bw = int(bin_width)
    if bw <= 1:
        return df_pos
    df = df_pos.copy()
    df["year_bin"] = (df["year"] // bw) * bw
    out = df.groupby("year_bin", as_index=False)[["x", "y", "z"]].mean()
    out = out.rename(columns={"year_bin": "year"})
    return out.sort_values("year").reset_index(drop=True)


# -----------------------------
# Plot helpers
# -----------------------------
def _add_epoch_ellipse(
    ax,
    xy: np.ndarray,
    *,
    n_std: float = 1.5,
    facecolor=(0.75, 0.75, 0.75),
    alpha: float = 0.10,
    edgecolor=(0.2, 0.2, 0.2, 0.35),
    lw: float = 1.0,
    zorder: int = 1,
    min_minor_frac: float = 0.18,  # for small-N fallback (keeps ellipse visible)
):
    """
    Add a covariance ellipse (2D) covering n_std standard deviations.

    Key poster fix:
      - Works with >=3 points normally (covariance).
      - For 2 points, draws a sensible "capsule-like" ellipse aligned to the segment.
      - For 1 point, skips.
    """
    xy = np.asarray(xy, dtype=float)
    n = xy.shape[0]
    if n < 2:
        return

    mean = xy.mean(axis=0)

    if n == 2:
        # Fallback: align ellipse to the line segment between the two points
        v = xy[1] - xy[0]
        dist = float(np.hypot(v[0], v[1]))
        if dist < 1e-12:
            return

        theta = float(np.degrees(np.arctan2(v[1], v[0])))
        # Major axis ~ distance; minor axis small fraction to keep visible
        width = max(1e-9, n_std * dist)
        height = max(1e-9, min_minor_frac * width)

    else:
        cov = np.cov(xy, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 1e-12)

        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]

        theta = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
        width, height = 2.0 * n_std * np.sqrt(vals[0]), 2.0 * n_std * np.sqrt(vals[1])

        # If one axis collapses, keep it visible
        height = max(height, min_minor_frac * max(width, 1e-9))

    e = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=theta,
        facecolor=facecolor,
        edgecolor=edgecolor,
        lw=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(e)


def _gradient_line_2d(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    years: np.ndarray,
    *,
    cmap: str = "viridis",
    lw: float = 5.0,
    alpha: float = 0.95,
) -> tuple[LineCollection, Normalize]:
    """Draw a 2D line where segments are colored by year."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    years = np.asarray(years, int)

    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)

    norm = Normalize(vmin=float(years.min()), vmax=float(years.max()))
    lc = LineCollection(segs, cmap=cmap, norm=norm)
    lc.set_array(years[:-1].astype(float))
    lc.set_linewidth(lw)
    lc.set_alpha(alpha)
    lc.set_capstyle("round")
    lc.set_joinstyle("round")
    ax.add_collection(lc)
    return lc, norm


def _label_start_end(ax, x, y, years, *, fs: int = 15, halo: bool = True):
    """Poster-safe start/end labels with offset + no clipping."""
    bbox = None
    if halo:
        bbox = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75)

    a0 = ax.annotate(
        f"{years[0]}",
        (x[0], y[0]),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=fs,
        weight="bold",
        bbox=bbox,
        zorder=6,
        annotation_clip=False,
    )
    a1 = ax.annotate(
        f"{years[-1]}",
        (x[-1], y[-1]),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=fs,
        weight="bold",
        bbox=bbox,
        zorder=6,
        annotation_clip=False,
    )
    a0.set_clip_on(False)
    a1.set_clip_on(False)


def _add_end_arrow(ax, x, y, *, color="black", lw: float = 2.8, alpha: float = 0.80):
    """Arrowhead on the final segment (colour-matched by default)."""
    if len(x) < 2:
        return
    ax.annotate(
        "",
        xy=(x[-1], y[-1]),
        xytext=(x[-2], y[-2]),
        arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, alpha=alpha, shrinkA=0, shrinkB=0),
        zorder=7,
    )


# -----------------------------
# Main
# -----------------------------
def plot_sib_blob_projections(
    *,
    term: str,
    inputs: SIBChangeSpaceYearlyInputs,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    diff_mode: str = "baseline_rel",

    # Poster-friendly simplification (trajectory only)
    bin_width: Optional[int] = 5,

    # Epoch blobs
    epochs: Optional[List[Tuple[int, int]]] = None,
    ellipse_n_std: float = 1.5,
    ellipse_alpha: float = 0.10,
    ellipse_edge_alpha: float = 0.35,
    ellipse_lw: float = 1.0,

    # IMPORTANT: make blobs stable even when trajectory is binned
    ellipse_use_unbinned: bool = True,  # <-- blobs from raw annual points; line from binned points

    # trajectory styling
    cmap: str = "viridis",
    line_lw: float = 5.0,
    point_size: int = 38,
    point_alpha: float = 0.95,

    # labels / layout
    title: Optional[str] = None,
    title_fs: int = 24,  # slightly smaller: more poster-balanced
    label_fs: int = 20,
    tick_fs: int = 15,
    show_grid: bool = False,
    add_end_arrow: bool = True,

    # margins (prevents touching frame)
    panel_margins: Tuple[float, float] = (0.06, 0.10),  # (xmargin, ymargin)

    # layout knobs (prevents overlap)
    figsize: Tuple[float, float] = (16.0, 5.4),
    dpi: int = 600,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
):
    """
    Poster-ready: 3 projections with epoch "blobs" (covariance ellipses) + year-colored trajectory.
    Panels:
      1) Breadth vs Intensity
      2) Breadth vs Sentiment
      3) Intensity vs Sentiment

    Best practice for posters:
      - Use 5-year binned trajectory for readability
      - BUT compute epoch ellipses from raw annual points (ellipse_use_unbinned=True)
        so blobs appear in *all* epochs and represent within-epoch variability.
    """

    # --- Load & align ---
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

    df = df_b.merge(df_i, on=inputs.year_col, how="inner").merge(df_s, on=inputs.year_col, how="inner")
    df = df.sort_values(inputs.year_col).reset_index(drop=True)

    if year_min is not None:
        df = df[df[inputs.year_col] >= int(year_min)]
    if year_max is not None:
        df = df[df[inputs.year_col] <= int(year_max)]
    df = df.sort_values(inputs.year_col).reset_index(drop=True)

    if df.empty or df.shape[0] < 2:
        raise ValueError("Not enough overlapping years (need at least 2) after filtering.")

    # --- Positions: raw (annual) + plot (binned) ---
    df_pos_raw = _compute_positions(df, inputs.year_col, diff_mode=diff_mode)

    df_pos_plot = df_pos_raw
    if bin_width and int(bin_width) > 1:
        df_pos_plot = _maybe_bin_years(df_pos_raw, bin_width)

    years = df_pos_plot["year"].to_numpy(int)
    x = df_pos_plot["x"].to_numpy(float)
    y = df_pos_plot["y"].to_numpy(float)
    z = df_pos_plot["z"].to_numpy(float)

    years_raw = df_pos_raw["year"].to_numpy(int)
    x_raw = df_pos_raw["x"].to_numpy(float)
    y_raw = df_pos_raw["y"].to_numpy(float)
    z_raw = df_pos_raw["z"].to_numpy(float)

    if epochs is None:
        lo, hi = int(years_raw.min()), int(years_raw.max())
        mid1 = lo + (hi - lo) // 3
        mid2 = lo + 2 * (hi - lo) // 3
        epochs = [(lo, mid1), (mid1 + 1, mid2), (mid2 + 1, hi)]

    # --- Figure / layout ---
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi, constrained_layout=False)

    # Space for title (top) + colorbar (bottom) + panel spacing
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.22, wspace=0.28)

    panels = [
        ("Breadth", "Intensity", x, y, x_raw, y_raw),
        ("Breadth", "Sentiment", x, z, x_raw, z_raw),
        ("Intensity", "Sentiment", y, z, y_raw, z_raw),
    ]

    cmap_obj = plt.get_cmap(cmap)
    last_lc: Optional[LineCollection] = None

    for ax, (xlbl, ylbl, xv, yv, xv_raw, yv_raw) in zip(axes, panels):
        ax.grid(bool(show_grid))
        ax.set_xlabel(xlbl, fontsize=label_fs)
        ax.set_ylabel(ylbl, fontsize=label_fs)
        ax.tick_params(labelsize=tick_fs)

        # Epoch ellipses behind the trajectory
        for (a, b) in epochs:
            if ellipse_use_unbinned:
                mask = (years_raw >= int(a)) & (years_raw <= int(b))
                pts = np.column_stack([xv_raw[mask], yv_raw[mask]])
            else:
                mask = (years >= int(a)) & (years <= int(b))
                pts = np.column_stack([xv[mask], yv[mask]])

            _add_epoch_ellipse(
                ax,
                pts,
                n_std=ellipse_n_std,
                alpha=ellipse_alpha,
                facecolor=(0.75, 0.75, 0.75),
                edgecolor=(0.2, 0.2, 0.2, ellipse_edge_alpha),
                lw=ellipse_lw,
                zorder=1,
            )

        # Gradient line + points
        lc, norm = _gradient_line_2d(ax, xv, yv, years, cmap=cmap, lw=line_lw, alpha=0.95)
        colors = cmap_obj(norm(years.astype(float)))

        ax.scatter(
            xv,
            yv,
            s=point_size,
            c=colors,
            edgecolors="none",
            alpha=point_alpha,
            zorder=4,
        )

        # Panel margins so nothing touches frame
        ax.margins(x=panel_margins[0], y=panel_margins[1])

        # Start/end labels with safe offsets + halo + no clipping
        _label_start_end(ax, xv, yv, years, fs=tick_fs, halo=True)

        # Final arrow for direction (colour matched to last point)
        if add_end_arrow:
            _add_end_arrow(ax, xv, yv, color=colors[-1], lw=max(2.2, line_lw * 0.55), alpha=0.80)

        last_lc = lc

    if title is None:
        title = "" #f"{term} — SIB trajectory ({diff_mode})"
    fig.suptitle(title, fontsize=title_fs, y=0.955)

    # Shared colorbar
    if last_lc is not None:
        cbar = fig.colorbar(last_lc, ax=axes, orientation="horizontal", pad=0.18, fraction=0.08)
        cbar.set_label("Year", fontsize=label_fs)
        cbar.ax.tick_params(labelsize=tick_fs)

    # Save
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(save_path, bbox_inches="tight")
        # also save vector by default for posters
        if save_path.suffix.lower() != ".pdf":
            fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    # Return the plotted trajectory (binned if requested)
    return df_pos_plot


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    inputs = SIBChangeSpaceYearlyInputs(
        arousal_csv="output/SIB_trends/schizophrenia_annual_arousal_indices.csv",
        valence_csv="output/SIB_trends/schizophrenia_annual_valence_indices.csv",
        breadth_csv="output/SIB_trends/breadth_scores_schizophrenia_yearly_nocap.csv",
        term_value="schizophrenia",
    )

    plot_sib_blob_projections(
        term="schizophrenia",
        inputs=inputs,
        year_min=1980,
        year_max=2025,
        diff_mode="baseline_rel",
        bin_width=5,  # trajectory smoothing
        epochs=[(1980, 1994), (1995, 2009), (2010, 2025)],
        ellipse_use_unbinned=True,  # blobs from annual points -> blobs show in all epochs
        save_path="output/plots/schizophrenia_SIB_blob_projections.png",
        show=True,
    )