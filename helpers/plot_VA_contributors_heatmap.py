#!/usr/bin/env python3
"""
Paper-ready contributor HEATMAPS + CSV + Word-friendly TSV tables (no bar charts).

Outputs for each metric (VALENCE, AROUSAL):
1) GLOBAL heatmap: top-N NEGATIVE and top-N POSITIVE contributors (two columns)
2) DECADAL heatmap: each decade column has its own top-N words (ranked by |contribution|)
3) CSV tables with scores for GLOBAL pos/neg and DECADAL abs-ranked
4) Optional Word-friendly TSV tables:
   - Extended abstract TSV (GLOBAL pos/neg) for one or two targets
   - Paper template TSV (2 targets x {Valence, Arousal}) showing ONLY same-direction contributors
     + optional arrows for freq increase/decrease (↑/↓/→)
     + optional absolute share-of-change percentages

Defaults:
- GLOBAL heatmap labels:   word (+0.012)
- DECADAL heatmap labels:  word   (NO scores, for readability)

Example:
python helpers/plot_VA_contributors_heatmap.py \
  --input output/valence_arousal_contributions/schizophrenia_valence_arousal_summary.txt \
  --top_n 10 \
  --out_dir output/valence_arousal_contributions/heatmaps \
  --paper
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
    """Safe filename: spaces->underscore, strip weird chars (Windows-friendly)."""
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
    tail = re.sub(r"^[ \t]*-+[ \t]*\n", "", tail, flags=re.M)  # dashed line(s)
    block = re.split(r"\n\s*\n", tail, maxsplit=1)[0].strip("\n")

    df = pd.read_fwf(StringIO(block))
    df.columns = [c.strip() for c in df.columns]

    if "word" not in df.columns:
        possible = [c for c in df.columns if c.lower().strip() == "word"]
        if possible:
            df = df.rename(columns={possible[0]: "word"})
        else:
            raise ValueError(
                f"Parsed table but couldn't find 'word' column. Columns: {df.columns.tolist()}"
            )

    df["word"] = df["word"].astype(str).str.strip()
    return df


def parse_global_tables(text: str) -> dict:
    val_pat = r"Top 30 global contributors to VALENCE\s*\n-+\s*\n"
    aro_pat = r"Top 30 global contributors to AROUSAL\s*\n-+\s*\n"
    return {
        "VALENCE": _extract_fwf_table(text, val_pat),
        "AROUSAL": _extract_fwf_table(text, aro_pat),
    }


def parse_decade_tables(text: str) -> dict:
    decade_tables = {}
    decade_iter = list(re.finditer(r"Decade:\s*(\d{4}s)\s*\n-+\s*\n", text))
    for i, m in enumerate(decade_iter):
        decade = m.group(1)
        start = m.end()
        end = decade_iter[i + 1].start() if i + 1 < len(decade_iter) else len(text)
        chunk = text[start:end]

        val_pat = rf"Top 30 contributors to VALENCE in {re.escape(decade)}\s*\n-+\s*\n"
        aro_pat = rf"Top 30 contributors to AROUSAL in {re.escape(decade)}\s*\n-+\s*\n"

        try:
            val_df = _extract_fwf_table(chunk, val_pat)
            aro_df = _extract_fwf_table(chunk, aro_pat)
        except ValueError:
            continue

        decade_tables[decade] = {"VALENCE": val_df, "AROUSAL": aro_df}

    return decade_tables


# -----------------------------
# Metric column helpers
# -----------------------------
def _cols_for_metric(metric: str):
    if metric == "VALENCE":
        return "valence_contribution", "abs_valence_contribution"
    return "arousal_contribution", "abs_arousal_contribution"


def _share_col_for_metric(metric: str) -> str:
    if metric == "VALENCE":
        return "valence_share_abs_pct"
    return "arousal_share_abs_pct"


def _coerce(df: pd.DataFrame, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# -----------------------------
# Selection for CSV export
# -----------------------------
def top_posneg(df: pd.DataFrame, metric: str, top_n: int) -> pd.DataFrame:
    contrib_col, abs_col = _cols_for_metric(metric)
    share_col = _share_col_for_metric(metric)
    d = _coerce(df, [contrib_col, abs_col, share_col, "delta_rel_freq", "total_count"])

    neg = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n).copy()
    pos = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n).copy()

    neg["direction"] = "negative"
    pos["direction"] = "positive"
    neg["rank"] = range(1, len(neg) + 1)
    pos["rank"] = range(1, len(pos) + 1)

    keep = ["rank", "direction", "word", contrib_col]
    for extra in ["delta_rel_freq", abs_col, share_col, "total_count"]:
        if extra in d.columns:
            keep.append(extra)

    return pd.concat([neg[keep], pos[keep]], ignore_index=True)


def top_abs(df: pd.DataFrame, metric: str, top_n: int) -> pd.DataFrame:
    contrib_col, abs_col = _cols_for_metric(metric)
    share_col = _share_col_for_metric(metric)
    d = _coerce(df, [contrib_col, abs_col, share_col, "delta_rel_freq", "total_count"])
    d = d.sort_values(abs_col, ascending=False).head(top_n).copy()
    d["direction"] = np.where(
        d[contrib_col] > 0, "positive",
        np.where(d[contrib_col] < 0, "negative", "zero")
    )
    d["rank"] = range(1, len(d) + 1)

    keep = ["rank", "direction", "word", contrib_col]
    for extra in ["delta_rel_freq", abs_col, share_col, "total_count"]:
        if extra in d.columns:
            keep.append(extra)
    return d[keep]


def export_csvs(
    target: str,
    metric: str,
    global_df: pd.DataFrame,
    decade_tables: dict,
    top_n: int,
    out_dir: Path
):
    safe_target = _safe_stem(target)

    g = top_posneg(global_df, metric, top_n)
    g.insert(0, "period", "GLOBAL")
    g.insert(1, "metric", metric)
    g.to_csv(out_dir / f"{safe_target}_{metric.lower()}_GLOBAL_posneg_top{top_n}.csv", index=False)

    if decade_tables:
        rows = []
        for decade in sorted(decade_tables.keys()):
            d_abs = top_abs(decade_tables[decade][metric], metric, top_n)
            d_abs.insert(0, "period", decade)
            d_abs.insert(1, "metric", metric)
            rows.append(d_abs)

        pd.concat(rows, ignore_index=True).to_csv(
            out_dir / f"{safe_target}_{metric.lower()}_DECADAL_abs_top{top_n}.csv",
            index=False
        )


# -----------------------------
# Heatmap matrix builders
# -----------------------------
def build_rank_matrix_global_posneg(global_df: pd.DataFrame, metric: str, top_n: int):
    contrib_col, abs_col = _cols_for_metric(metric)
    d = _coerce(global_df, [contrib_col, abs_col])

    neg = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n)
    pos = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n)

    cols = ["NEGATIVE", "POSITIVE"]
    ranks = list(range(1, top_n + 1))
    values = pd.DataFrame(index=ranks, columns=cols, dtype=float)
    labels = pd.DataFrame(index=ranks, columns=cols, dtype=str)

    for i, row in enumerate(neg.itertuples(index=False), start=1):
        labels.loc[i, "NEGATIVE"] = str(getattr(row, "word")).strip()
        values.loc[i, "NEGATIVE"] = float(getattr(row, contrib_col))

    for i, row in enumerate(pos.itertuples(index=False), start=1):
        labels.loc[i, "POSITIVE"] = str(getattr(row, "word")).strip()
        values.loc[i, "POSITIVE"] = float(getattr(row, contrib_col))

    return values.fillna(0.0), labels.fillna("")


def build_rank_matrix_decadal_abs(decade_tables: dict, metric: str, top_n: int):
    contrib_col, abs_col = _cols_for_metric(metric)

    cols = sorted(decade_tables.keys())
    ranks = list(range(1, top_n + 1))

    values = pd.DataFrame(index=ranks, columns=cols, dtype=float)
    labels = pd.DataFrame(index=ranks, columns=cols, dtype=str)

    for decade in cols:
        df = _coerce(decade_tables[decade][metric], [contrib_col, abs_col])
        df = df.sort_values(abs_col, ascending=False).head(top_n)

        for i, row in enumerate(df.itertuples(index=False), start=1):
            labels.loc[i, decade] = str(getattr(row, "word")).strip()
            values.loc[i, decade] = float(getattr(row, contrib_col))

    return values.fillna(0.0), labels.fillna("")


# -----------------------------
# Plotting
# -----------------------------
def _apply_style(paper: bool):
    base = {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 120,
        "savefig.dpi": 600,
    }
    if paper:
        base.update({
            "font.size": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        })
    plt.rcParams.update(base)


def _save_figure(fig, out_base: Path, formats=("png", "pdf"), dpi: int = 600):
    for fmt in formats:
        fig.savefig(out_base.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight")


def _format_cell_label(word: str, val: float, label_mode: str, decimals: int) -> str:
    """
    label_mode:
      - word
      - word_score           -> word (+0.012)
      - word_score_newline   -> word\\n(+0.012)
      - score_only           -> (+0.012)
    """
    if label_mode == "word":
        return f"{word}"
    if label_mode == "score_only":
        return f"({val:+.{decimals}f})"
    if label_mode == "word_score_newline":
        return f"{word}\n({val:+.{decimals}f})"
    return f"{word} ({val:+.{decimals}f})"


def plot_heatmap_ranked(
    values: pd.DataFrame,
    labels: pd.DataFrame,
    title: Optional[str],
    out_base: Path,
    paper: bool,
    formats=("png", "pdf"),
    dpi: int = 600,
    show: bool = False,
    label_mode: str = "word_score",
    label_decimals: int = 3,
    font_size: Optional[int] = None,
    x_rotation: int = 35,
):
    """Heatmap centered at 0; cell color encodes signed contribution; cell text via label_mode."""
    data = values.values.astype(float)
    n_rows, n_cols = values.shape

    fig_h = max(3.8, 0.48 * n_rows + 1.0)
    fig_w = max(6.3, 1.25 * n_cols + 1.6)

    vmax = float(np.nanmax(np.abs(data))) if data.size else 1.0
    if vmax == 0:
        vmax = 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(data, aspect="auto", cmap="RdBu_r", norm=norm)

    if title:
        ax.set_title(title, pad=10)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(values.columns, rotation=x_rotation, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([f"#{i}" for i in values.index])

    ax.set_xticks(np.arange(-.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n_rows, 1), minor=True)
    ax.grid(which="minor", linewidth=0.6, alpha=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)

    if font_size is None:
        fs = 11 if paper else 10
        if label_mode in ("word_score", "word_score_newline", "score_only"):
            fs = 10 if paper else 9
        if n_cols >= 7:
            fs -= 1
        if n_cols >= 10:
            fs -= 1
        fs = max(7, fs)
    else:
        fs = font_size

    for r in range(n_rows):
        for c in range(n_cols):
            word = labels.iat[r, c]
            if not isinstance(word, str) or not word.strip():
                continue
            val = data[r, c]
            txt = _format_cell_label(word.strip(), val, label_mode, label_decimals)
            text_color = "white" if abs(val) > 0.60 * vmax else "black"
            ax.text(c, r, txt, ha="center", va="center", fontsize=fs, color=text_color)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Contribution (centered at 0)")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    _save_figure(fig, out_base, formats=formats, dpi=dpi)

    if show:
        plt.show()
    plt.close(fig)


# -----------------------------
# Runner
# -----------------------------
def run_from_summary_file(
    summary_path: str,
    top_n: int,
    out_dir: str,
    paper: bool,
    formats=("png", "pdf"),
    dpi: int = 600,
    show: bool = False,
    global_label_mode: str = "word_score",
    decadal_label_mode: str = "word",
    label_decimals: int = 3,
    global_font_size: Optional[int] = None,
    decadal_font_size: Optional[int] = None,
):
    _apply_style(paper)

    summary_path = Path(summary_path)
    text = summary_path.read_text(encoding="utf-8")

    target = _get_target_name(text, summary_path.stem)
    safe_target = _safe_stem(target)

    globals_ = parse_global_tables(text)
    decades = parse_decade_tables(text)

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    for metric in ["VALENCE", "AROUSAL"]:
        export_csvs(target, metric, globals_[metric], decades, top_n, out_dir_path)

        g_vals, g_lbls = build_rank_matrix_global_posneg(globals_[metric], metric, top_n)
        g_title = None if paper else f"{target} — {metric} (GLOBAL: top ±{top_n})"
        g_out = out_dir_path / f"{safe_target}_{metric.lower()}_GLOBAL_posneg_top{top_n}"
        plot_heatmap_ranked(
            g_vals, g_lbls, g_title, g_out,
            paper=paper, formats=formats, dpi=dpi, show=show,
            label_mode=global_label_mode, label_decimals=label_decimals,
            font_size=global_font_size, x_rotation=35
        )

        if decades:
            d_vals, d_lbls = build_rank_matrix_decadal_abs(decades, metric, top_n)
            d_title = None if paper else f"{target} — {metric} top-{top_n} (each decade, |contrib|)"
            d_out = out_dir_path / f"{safe_target}_{metric.lower()}_DECADAL_abs_top{top_n}"
            plot_heatmap_ranked(
                d_vals, d_lbls, d_title, d_out,
                paper=paper, formats=formats, dpi=dpi, show=show,
                label_mode=decadal_label_mode, label_decimals=label_decimals,
                font_size=decadal_font_size, x_rotation=35
            )


# -----------------------------
# Extended-abstract (Word) TSV table export (GLOBAL pos/neg)
# -----------------------------
def _top_posneg_lists_formatted(
    global_df: pd.DataFrame,
    metric: str,
    top_n: int,
    decimals: int = 3,
    share_decimals: int = 2,
    replace_underscores: bool = True,
    include_share: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (pos_list, neg_list) as strings like: word (+0.012) / word (-0.012)."""
    contrib_col, abs_col = _cols_for_metric(metric)
    share_col = _share_col_for_metric(metric)
    d = _coerce(global_df, [contrib_col, abs_col, share_col])

    pos = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n)
    neg = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n)

    def fmt(row):
        w = _pretty_word(row["word"], replace_underscores=replace_underscores)
        v = float(row[contrib_col])

        share_txt = ""
        if include_share and share_col in row.index and pd.notna(row[share_col]):
            share_txt = f", {float(row[share_col]):.{share_decimals}f}%"

        return f"{w} ({v:+.{decimals}f}{share_txt})"

    pos_list = [fmt(r) for _, r in pos.iterrows()]
    neg_list = [fmt(r) for _, r in neg.iterrows()]

    pos_list += [""] * (top_n - len(pos_list))
    neg_list += [""] * (top_n - len(neg_list))
    return pos_list, neg_list


def export_extended_abstract_tsv(
    summary_path_a: str,
    out_dir: str,
    metric: str,
    top_n: int,
    summary_path_b: Optional[str] = None,
    decimals: int = 3,
    share_decimals: int = 2,
    pretty_words: bool = True,
    include_share: bool = False,
    caption: Optional[str] = None,
) -> Path:
    """
    Writes a Word-friendly TSV table.
    - If summary_path_b is None: 2 columns (Positive/Negative) for one target.
    - If summary_path_b is set:  4 columns (A pos/neg + B pos/neg) for two targets.
    """
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    pA = Path(summary_path_a)
    tA = pA.read_text(encoding="utf-8")
    target_a = _get_target_name(tA, pA.stem)
    globals_a = parse_global_tables(tA)[metric]
    pos_a, neg_a = _top_posneg_lists_formatted(
        globals_a, metric, top_n,
        decimals=decimals,
        share_decimals=share_decimals,
        replace_underscores=pretty_words,
        include_share=include_share,
    )

    metric_name = "Valence" if metric == "VALENCE" else "Arousal"

    if not summary_path_b:
        if caption is None:
            caption = (
                f"Table X. Top {top_n} global positive and negative contributors to the {metric_name} index "
                f"for sentences containing {_pretty_word(target_a, pretty_words)}."
            )

        lines = [caption, "", "Positive\tNegative"]
        for i in range(top_n):
            lines.append(f"{pos_a[i]}\t{neg_a[i]}")

        base = f"{_safe_stem(target_a)}_{metric.lower()}_GLOBAL_posneg_top{top_n}_extended_abstract"
        out_path = out_dir_path / f"{base}.tsv"
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    pB = Path(summary_path_b)
    tB = pB.read_text(encoding="utf-8")
    target_b = _get_target_name(tB, pB.stem)
    globals_b = parse_global_tables(tB)[metric]
    pos_b, neg_b = _top_posneg_lists_formatted(
        globals_b, metric, top_n,
        decimals=decimals,
        share_decimals=share_decimals,
        replace_underscores=pretty_words,
        include_share=include_share,
    )

    if caption is None:
        caption = (
            f"Table X. Top {top_n} global positive and negative contributors to the {metric_name} index "
            f"for sentences containing {_pretty_word(target_a, pretty_words)} and {_pretty_word(target_b, pretty_words)}."
        )

    lines = [
        caption,
        "",
        f"{_pretty_word(target_a, pretty_words)}\t\t{_pretty_word(target_b, pretty_words)}\t",
        "Positive\tNegative\tPositive\tNegative",
    ]
    for i in range(top_n):
        lines.append(f"{pos_a[i]}\t{neg_a[i]}\t{pos_b[i]}\t{neg_b[i]}")

    base = f"{_safe_stem(target_a)}_vs_{_safe_stem(target_b)}_{metric.lower()}_GLOBAL_posneg_top{top_n}_extended_abstract"
    out_path = out_dir_path / f"{base}.tsv"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# -----------------------------
# Paper table (directional-only) TSV export
# -----------------------------
def _net_direction_label(global_df: pd.DataFrame, metric: str) -> str:
    """Return 'rise' if net change >= 0 else 'fall' (sum of contributions)."""
    contrib_col, _ = _cols_for_metric(metric)
    d = _coerce(global_df, [contrib_col])
    net = float(pd.to_numeric(d[contrib_col], errors="coerce").fillna(0).sum())
    return "rise" if net >= 0 else "fall"


def _freq_arrow(delta_rel_freq: Optional[float]) -> str:
    """Arrow showing whether the word's relative frequency increased or decreased."""
    if delta_rel_freq is None or (isinstance(delta_rel_freq, float) and np.isnan(delta_rel_freq)):
        return ""
    if delta_rel_freq > 0:
        return "↑"
    if delta_rel_freq < 0:
        return "↓"
    return "→"


def _top_directional_only_formatted(
    global_df: pd.DataFrame,
    metric: str,
    top_n: int,
    decimals: int = 3,
    share_decimals: int = 2,
    replace_underscores: bool = True,
    include_score: bool = True,
    include_share: bool = True,
    include_freq_arrow: bool = True,
) -> list[str]:
    """
    If overall net change is rise: keep positive contributors only (rank desc).
    If overall net change is fall: keep negative contributors only (rank asc).

    Example output:
      word (+0.012, 3.45%) ↑
      word (-0.012, 2.11%) ↓
    """
    contrib_col, _ = _cols_for_metric(metric)
    share_col = _share_col_for_metric(metric)

    cols = [contrib_col]
    if "delta_rel_freq" in global_df.columns:
        cols.append("delta_rel_freq")
    if share_col in global_df.columns:
        cols.append(share_col)

    d = _coerce(global_df, cols)

    direction = _net_direction_label(d, metric)

    if direction == "rise":
        sel = d[d[contrib_col] > 0].sort_values(contrib_col, ascending=False).head(top_n)
    else:
        sel = d[d[contrib_col] < 0].sort_values(contrib_col, ascending=True).head(top_n)

    items = []
    for _, row in sel.iterrows():
        w = _pretty_word(row["word"], replace_underscores=replace_underscores)
        v = float(row[contrib_col])

        share_txt = ""
        has_share = share_col in row.index and pd.notna(row[share_col])
        if include_share and has_share:
            share_txt = f", {float(row[share_col]):.{share_decimals}f}%"

        arr = ""
        if include_freq_arrow and ("delta_rel_freq" in row.index):
            arr = _freq_arrow(float(row["delta_rel_freq"]))

        if include_score and include_share and has_share:
            s = f"{w} ({v:+.{decimals}f}{share_txt})"
        elif include_score:
            s = f"{w} ({v:+.{decimals}f})"
        elif include_share and has_share:
            s = f"{w} ({float(row[share_col]):.{share_decimals}f}%)"
        else:
            s = f"{w}"

        if arr:
            s = f"{s} {arr}"

        items.append(s)

    items += [""] * (top_n - len(items))
    return items


def export_paper_template_tsv(
    summary_path_a: str,
    summary_path_b: str,
    out_dir: str,
    top_n: int = 10,
    decimals: int = 3,
    share_decimals: int = 2,
    pretty_words: bool = True,
    include_score: bool = True,
    include_share: bool = True,
    include_freq_arrow: bool = True,
    caption: Optional[str] = None,
) -> Path:
    """
    Writes a single Word-friendly TSV in the template:
      schizophrenia | schizophrenia | schizophrenic | schizophrenic
           Valence  |    Arousal    |    Valence    |    Arousal

    Rows are ranked lists (no explicit rank numbers).
    """
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    pA = Path(summary_path_a)
    tA = pA.read_text(encoding="utf-8")
    target_a = _get_target_name(tA, pA.stem)
    globals_a = parse_global_tables(tA)

    pB = Path(summary_path_b)
    tB = pB.read_text(encoding="utf-8")
    target_b = _get_target_name(tB, pB.stem)
    globals_b = parse_global_tables(tB)

    a_val = _top_directional_only_formatted(
        globals_a["VALENCE"], "VALENCE", top_n,
        decimals=decimals,
        share_decimals=share_decimals,
        replace_underscores=pretty_words,
        include_score=include_score,
        include_share=include_share,
        include_freq_arrow=include_freq_arrow,
    )
    a_aro = _top_directional_only_formatted(
        globals_a["AROUSAL"], "AROUSAL", top_n,
        decimals=decimals,
        share_decimals=share_decimals,
        replace_underscores=pretty_words,
        include_score=include_score,
        include_share=include_share,
        include_freq_arrow=include_freq_arrow,
    )
    b_val = _top_directional_only_formatted(
        globals_b["VALENCE"], "VALENCE", top_n,
        decimals=decimals,
        share_decimals=share_decimals,
        replace_underscores=pretty_words,
        include_score=include_score,
        include_share=include_share,
        include_freq_arrow=include_freq_arrow,
    )
    b_aro = _top_directional_only_formatted(
        globals_b["AROUSAL"], "AROUSAL", top_n,
        decimals=decimals,
        share_decimals=share_decimals,
        replace_underscores=pretty_words,
        include_score=include_score,
        include_share=include_share,
        include_freq_arrow=include_freq_arrow,
    )

    if caption is None:
        cap = (
            f"Table 1. Top {top_n} GLOBAL contributors to the net change in Valence and Arousal indices "
            f"for sentences containing {_pretty_word(target_a, pretty_words)} and {_pretty_word(target_b, pretty_words)}. "
            f"Only contributors in the same direction as the overall net change are shown (rise-only or fall-only). "
        )
        if include_score and include_share:
            cap += "Parentheses show signed contributions and absolute share of total change. "
        elif include_score:
            cap += "Parentheses show signed contributions. "
        elif include_share:
            cap += "Parentheses show absolute share of total change. "
        if include_freq_arrow:
            cap += "Arrows indicate whether the word’s relative frequency increased (↑) or decreased (↓) over the study period."
        caption = cap

    lines = []
    lines.append(caption)
    lines.append("")
    lines.append(f"{_pretty_word(target_a, pretty_words)}\t\t{_pretty_word(target_b, pretty_words)}\t")
    lines.append("Valence\tArousal\tValence\tArousal")
    for i in range(top_n):
        lines.append(f"{a_val[i]}\t{a_aro[i]}\t{b_val[i]}\t{b_aro[i]}")

    out_name = f"{_safe_stem(target_a)}_vs_{_safe_stem(target_b)}_GLOBAL_VA_top{top_n}_paper_table.tsv"
    out_path = out_dir_path / out_name
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Paper-ready valence/arousal contributor heatmaps + CSVs + TSV tables."
    )
    parser.add_argument("--input", required=True, help="Path to *valence_arousal_summary.txt")
    parser.add_argument("--top_n", type=int, default=10, help="Top-N words.")
    parser.add_argument("--out_dir", required=True, help="Directory to save figures + CSVs + TSVs.")
    parser.add_argument("--paper", action="store_true", help="Paper-friendly styling.")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="Output formats.")
    parser.add_argument("--dpi", type=int, default=600, help="DPI for raster outputs (png).")
    parser.add_argument("--show", action="store_true", help="Show figures interactively (usually off).")

    parser.add_argument(
        "--global_label_mode",
        default="word_score",
        choices=["word", "word_score", "word_score_newline", "score_only"],
        help="Cell label format for GLOBAL heatmaps.",
    )
    parser.add_argument(
        "--decadal_label_mode",
        default="word",
        choices=["word", "word_score", "word_score_newline", "score_only"],
        help="Cell label format for DECADAL heatmaps.",
    )
    parser.add_argument("--label_decimals", type=int, default=3)
    parser.add_argument("--global_font_size", type=int, default=None)
    parser.add_argument("--decadal_font_size", type=int, default=None)

    # Extended abstract TSV (pos/neg)
    parser.add_argument(
        "--extended_abstract_table",
        action="store_true",
        help="Export Word-friendly TSV table(s) for extended abstracts (GLOBAL pos/neg).",
    )
    parser.add_argument(
        "--compare",
        default=None,
        help="Optional: second summary file to export a single 4-column comparison TSV.",
    )
    parser.add_argument(
        "--table_metric",
        default="VALENCE",
        choices=["VALENCE", "AROUSAL", "BOTH"],
        help="Which metric(s) to export for extended abstract TSV.",
    )
    parser.add_argument("--table_decimals", type=int, default=3)
    parser.add_argument("--table_share_decimals", type=int, default=2)
    parser.add_argument("--table_pretty_words", action="store_true")
    parser.add_argument(
        "--extended_abstract_include_share",
        action="store_true",
        help="Include absolute share-of-change percentages in extended abstract TSV entries.",
    )

    # Paper template TSV (directional-only)
    parser.add_argument(
        "--paper_table",
        action="store_true",
        help="Export a 4-column Word TSV (two targets x Valence/Arousal) showing ONLY same-direction contributors.",
    )
    parser.add_argument("--paper_table_no_scores", action="store_true")
    parser.add_argument("--paper_table_no_shares", action="store_true")
    parser.add_argument("--paper_table_no_arrows", action="store_true")

    args = parser.parse_args()

    # plots + csvs
    run_from_summary_file(
        summary_path=args.input,
        top_n=args.top_n,
        out_dir=args.out_dir,
        paper=args.paper,
        formats=tuple(args.formats),
        dpi=args.dpi,
        show=args.show,
        global_label_mode=args.global_label_mode,
        decadal_label_mode=args.decadal_label_mode,
        label_decimals=args.label_decimals,
        global_font_size=args.global_font_size,
        decadal_font_size=args.decadal_font_size,
    )

    # extended abstract TSV(s)
    if args.extended_abstract_table:
        metrics = ["VALENCE", "AROUSAL"] if args.table_metric == "BOTH" else [args.table_metric]
        for met in metrics:
            out_path = export_extended_abstract_tsv(
                summary_path_a=args.input,
                summary_path_b=args.compare,
                metric=met,
                top_n=args.top_n,
                out_dir=args.out_dir,
                decimals=args.table_decimals,
                share_decimals=args.table_share_decimals,
                pretty_words=args.table_pretty_words,
                include_share=args.extended_abstract_include_share,
            )
            print(f"Wrote extended abstract table: {out_path}")

    # paper directional-only TSV
    if args.paper_table:
        if not args.compare:
            raise ValueError("--paper_table requires --compare (second summary file).")
        out_path = export_paper_template_tsv(
            summary_path_a=args.input,
            summary_path_b=args.compare,
            out_dir=args.out_dir,
            top_n=args.top_n,
            decimals=args.table_decimals,
            share_decimals=args.table_share_decimals,
            pretty_words=args.table_pretty_words,
            include_score=not args.paper_table_no_scores,
            include_share=not args.paper_table_no_shares,
            include_freq_arrow=not args.paper_table_no_arrows,
        )
        print(f"Wrote paper-template table: {out_path}")