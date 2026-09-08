#!/usr/bin/env python3
"""
Valence-only contributor heatmaps + CSV + Word-friendly TSV
for one target in one phase.

This version is designed for phase-specific decomposition of a curvilinear trend
(e.g., schizophrenia valence), and reports only contributors in the same direction
as the phase shift:

- decline  -> negative contributors only
- rebound  -> positive contributors only

Expected input:
One summary text file for a single target and a single phase.
This script reads only VALENCE contributors.

Outputs:
1) One directional heatmap for the phase
2) One CSV table for the phase
3) One Word-friendly TSV table for the phase
"""

import os
import re
from io import StringIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# -----------------------------
# Small utils
# -----------------------------
def _safe_stem(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s).strip())


def _pretty_word(word: str, replace_underscores: bool = True) -> str:
    w = str(word).strip()
    return w.replace("_", " ") if replace_underscores else w


def _get_target_name(text: str, fallback: str) -> str:
    m = re.search(r"Valence\s*&\s*Arousal contributions for target:\s*(.+)\n", text)
    return m.group(1).strip() if m else fallback


# -----------------------------
# Parsing helpers
# -----------------------------
def _extract_fwf_table(text: str, start_pat: str) -> pd.DataFrame:
    m = re.search(start_pat, text, flags=re.S)
    if not m:
        raise ValueError(f"Could not find table start pattern:\n{start_pat}")

    tail = text[m.end():]
    tail = re.sub(r"^[ \t]*-+[ \t]*\n", "", tail, flags=re.M)
    block = re.split(r"\n\s*\n", tail, maxsplit=1)[0].strip("\n")

    df = pd.read_fwf(StringIO(block))
    df.columns = [c.strip() for c in df.columns]

    if "word" not in df.columns:
        possible = [c for c in df.columns if c.lower().strip() == "word"]
        if possible:
            df = df.rename(columns={possible[0]: "word"})
        else:
            raise ValueError(f"Couldn't find 'word' column. Columns: {df.columns.tolist()}")

    df["word"] = df["word"].astype(str).str.strip()
    return df


def parse_global_valence_table(text: str) -> pd.DataFrame:
    val_pat = r"Top 30 global contributors to VALENCE\s*\n-+\s*\n"
    return _extract_fwf_table(text, val_pat)


# -----------------------------
# Metric column helpers
# -----------------------------
def _coerce(df: pd.DataFrame, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# -----------------------------
# Directional selection
# -----------------------------
def select_directional_valence(df: pd.DataFrame, top_n: int, phase_direction: str) -> pd.DataFrame:
    """
    phase_direction:
      - 'decline' -> keep negative valence contributors only
      - 'rebound' -> keep positive valence contributors only
    """
    contrib_col = "valence_contribution"
    abs_col = "abs_valence_contribution"
    share_col = "valence_share_abs_pct"

    d = _coerce(df, [contrib_col, abs_col, share_col, "delta_rel_freq", "total_count"])

    if phase_direction == "decline":
        sel = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n).copy()
        sel["direction"] = "negative"
    elif phase_direction == "rebound":
        sel = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n).copy()
        sel["direction"] = "positive"
    else:
        raise ValueError("phase_direction must be one of: decline, rebound")

    sel["rank"] = range(1, len(sel) + 1)

    keep = ["rank", "direction", "word", contrib_col]
    for extra in ["delta_rel_freq", abs_col, share_col, "total_count"]:
        if extra in d.columns:
            keep.append(extra)

    return sel[keep]


# -----------------------------
# Heatmap helpers
# -----------------------------
def build_rank_matrix_directional_valence(global_df: pd.DataFrame, top_n: int, phase_direction: str):
    contrib_col = "valence_contribution"
    d = _coerce(global_df, [contrib_col, "abs_valence_contribution"])

    if phase_direction == "decline":
        sel = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n)
        col_name = "NEGATIVE"
    else:
        sel = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n)
        col_name = "POSITIVE"

    ranks = list(range(1, top_n + 1))
    values = pd.DataFrame(index=ranks, columns=[col_name], dtype=float)
    labels = pd.DataFrame(index=ranks, columns=[col_name], dtype=str)

    for i, row in enumerate(sel.itertuples(index=False), start=1):
        labels.loc[i, col_name] = str(getattr(row, "word")).strip()
        values.loc[i, col_name] = float(getattr(row, contrib_col))

    return values.fillna(0.0), labels.fillna("")


def _apply_style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 600,
    })


def _save_figure(fig, out_base: Path, formats=("png", "pdf"), dpi: int = 600):
    for fmt in formats:
        fig.savefig(out_base.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight")


def plot_heatmap_ranked(
    values: pd.DataFrame,
    labels: pd.DataFrame,
    title: Optional[str],
    out_base: Path,
    formats=("png", "pdf"),
    dpi: int = 600,
):
    data = values.values.astype(float)
    n_rows, n_cols = values.shape

    fig_h = max(3.8, 0.48 * n_rows + 1.0)
    fig_w = max(4.8, 1.2 * n_cols + 1.6)

    vmax = float(np.nanmax(np.abs(data))) if data.size else 1.0
    if vmax == 0:
        vmax = 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(data, aspect="auto", cmap="RdBu_r", norm=norm)

    if title:
        ax.set_title(title, pad=10)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(values.columns)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([f"#{i}" for i in values.index])

    for r in range(n_rows):
        for c in range(n_cols):
            word = labels.iat[r, c]
            if not isinstance(word, str) or not word.strip():
                continue
            val = data[r, c]
            txt = f"{word} ({val:+.3f})"
            text_color = "white" if abs(val) > 0.60 * vmax else "black"
            ax.text(c, r, txt, ha="center", va="center", fontsize=9, color=text_color)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Valence contribution")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    _save_figure(fig, out_base, formats=formats, dpi=dpi)
    plt.close(fig)


# -----------------------------
# TSV export
# -----------------------------
def _directional_list_formatted(
    global_df: pd.DataFrame,
    top_n: int,
    phase_direction: str,
    decimals: int = 3,
    share_decimals: int = 2,
    replace_underscores: bool = True,
    include_share: bool = True,
) -> list[str]:
    contrib_col = "valence_contribution"
    share_col = "valence_share_abs_pct"

    d = _coerce(global_df, [contrib_col, share_col])

    if phase_direction == "decline":
        sel = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n)
    else:
        sel = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n)

    def fmt(row):
        w = _pretty_word(row["word"], replace_underscores=replace_underscores)
        v = float(row[contrib_col])
        share_txt = ""
        if include_share and share_col in row.index and pd.notna(row[share_col]):
            share_txt = f", {float(row[share_col]):.{share_decimals}f}%"
        return f"{w} ({v:+.{decimals}f}{share_txt})"

    items = [fmt(r) for _, r in sel.iterrows()]
    items += [""] * (top_n - len(items))
    return items


def export_phase_tsv(
    summary_path: str,
    phase_label: str,
    phase_direction: str,
    out_dir: str,
    top_n: int = 10,
) -> Path:
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    p = Path(summary_path)
    text = p.read_text(encoding="utf-8")
    target = _get_target_name(text, p.stem)
    g = parse_global_valence_table(text)

    items = _directional_list_formatted(g, top_n, phase_direction)

    direction_word = "negative" if phase_direction == "decline" else "positive"
    movement_word = "decline" if phase_direction == "decline" else "rebound"

    caption = (
        f"Table X. Top {top_n} {direction_word} global contributors to valence {movement_word} "
        f"for {_pretty_word(target)} in {phase_label}."
    )

    lines = [
        caption,
        "",
        f"{phase_label}",
        direction_word.capitalize(),
    ]
    for i in range(top_n):
        lines.append(f"{items[i]}")

    out_name = f"{_safe_stem(target)}_valence_{_safe_stem(phase_label)}_{phase_direction}.tsv"
    out_path = out_dir_path / out_name
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# -----------------------------
# Runner
# -----------------------------
def run_phase_valence(
    input_path: str,
    phase_label: str,
    phase_direction: str,
    top_n: int,
    out_dir: str,
):
    _apply_style()

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    summary_path = Path(input_path)
    text = summary_path.read_text(encoding="utf-8")
    target = _get_target_name(text, summary_path.stem)
    safe_target = _safe_stem(target)

    global_df = parse_global_valence_table(text)

    # CSV
    csv_df = select_directional_valence(global_df, top_n, phase_direction)
    csv_df.insert(0, "phase", phase_label)
    csv_df.insert(1, "phase_direction", phase_direction)
    csv_df.to_csv(
        out_dir_path / f"{safe_target}_valence_{_safe_stem(phase_label)}_{phase_direction}_top{top_n}.csv",
        index=False
    )

    # heatmap
    vals, lbls = build_rank_matrix_directional_valence(global_df, top_n, phase_direction)
    direction_word = "decline" if phase_direction == "decline" else "rebound"
    out_base = out_dir_path / f"{safe_target}_valence_{_safe_stem(phase_label)}_{phase_direction}_top{top_n}"
    plot_heatmap_ranked(vals, lbls, f"{target} — Valence ({phase_label}; {direction_word})", out_base)

    # TSV
    tsv_path = export_phase_tsv(
        summary_path=input_path,
        phase_label=phase_label,
        phase_direction=phase_direction,
        out_dir=out_dir,
        top_n=top_n,
    )
    print(f"Wrote phase table: {tsv_path}")


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Valence-only directional contributor outputs for one target in one phase."
    )
    parser.add_argument("--input", required=True, help="Phase summary file")
    parser.add_argument("--phase_label", required=True, help="Label for the phase (e.g. 1985-2005)")
    parser.add_argument(
        "--phase_direction",
        required=True,
        choices=["decline", "rebound"],
        help="Direction of the phase shift"
    )
    parser.add_argument("--top_n", type=int, default=10)
    parser.add_argument("--out_dir", required=True)

    args = parser.parse_args()

    run_phase_valence(
        input_path=args.input,
        phase_label=args.phase_label,
        phase_direction=args.phase_direction,
        top_n=args.top_n,
        out_dir=args.out_dir,
    )