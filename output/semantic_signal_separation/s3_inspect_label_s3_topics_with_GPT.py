from __future__ import annotations

import argparse
import ast
import json
import textwrap
from pathlib import Path
from typing import Any, List

import pandas as pd


# -----------------------
# parsing + formatting
# -----------------------
def _parse_maybe_list(x: Any) -> List[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if isinstance(x, list):
        return [str(t) for t in x]
    s = str(x).strip()
    if not s:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            v = parser(s)
            if isinstance(v, list):
                return [str(t) for t in v]
        except Exception:
            pass
    return [t.strip() for t in s.split(",") if t.strip()]


def _wrap(s: Any, width: int) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip()
    if not s:
        return ""
    return "\n".join(textwrap.wrap(s, width=width))


def _preview_list(xs: List[str], k: int = 6) -> str:
    xs = [x for x in xs if str(x).strip()]
    if not xs:
        return ""
    head = xs[:k]
    tail = "" if len(xs) <= k else f" …(+{len(xs)-k})"
    return ", ".join(head) + tail


def _preview_terms(s: Any, k: int = 10) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    parts = [t.strip() for t in str(s).split(",") if t.strip()]
    head = parts[:k]
    tail = "" if len(parts) <= k else f" …(+{len(parts)-k})"
    return ", ".join(head) + tail


# -----------------------
# IO
# -----------------------
def load_topics_gpt(tsv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    if "topic" in df.columns:
        df["topic"] = pd.to_numeric(df["topic"], errors="coerce").astype("Int64")
        df = df.sort_values("topic")
    return df


# -----------------------
# card output
# -----------------------
def format_topic_card(
    row: pd.Series,
    *,
    wrap_width: int = 88,
    k_terms_preview: int = 18,
    k_keywords_full: int = 30,
) -> str:
    topic = row.get("topic", "")
    axis = _wrap(row.get("axis_label", ""), wrap_width)
    hi_pole = _wrap(row.get("high_pole_label", ""), wrap_width)
    lo_pole = _wrap(row.get("low_pole_label", ""), wrap_width)
    conf = row.get("confidence", "")
    quality = row.get("quality", "")
    notes = _wrap(row.get("notes", ""), wrap_width)

    hi_kw = _parse_maybe_list(row.get("high_keywords", ""))
    lo_kw = _parse_maybe_list(row.get("low_keywords", ""))

    pos_terms_prev = _preview_terms(row.get("positive_terms", ""), k=k_terms_preview)
    neg_terms_prev = _preview_terms(row.get("negative_terms", ""), k=k_terms_preview)

    hi_kw_s = ", ".join(hi_kw[:k_keywords_full])
    lo_kw_s = ", ".join(lo_kw[:k_keywords_full])

    lines = []
    lines.append("=" * 96)
    lines.append(f"TOPIC {topic}")
    lines.append("-" * 96)
    if axis:
        lines.append(f"Axis: {axis}")
    if hi_pole:
        lines.append(f"High pole: {hi_pole}")
    if lo_pole:
        lines.append(f"Low pole: {lo_pole}")
    lines.append(f"Confidence: {conf}    Quality: {quality}")
    lines.append("-" * 96)
    lines.append("High keywords:")
    lines.append(_wrap(hi_kw_s, wrap_width) if hi_kw_s else "(none)")
    lines.append("")
    lines.append("Low keywords:")
    lines.append(_wrap(lo_kw_s, wrap_width) if lo_kw_s else "(none)")
    lines.append("-" * 96)
    lines.append("Positive terms (preview):")
    lines.append(_wrap(pos_terms_prev, wrap_width) if pos_terms_prev else "(none)")
    lines.append("")
    lines.append("Negative terms (preview):")
    lines.append(_wrap(neg_terms_prev, wrap_width) if neg_terms_prev else "(none)")
    lines.append("-" * 96)
    if notes:
        lines.append("Notes:")
        lines.append(notes)
    err = str(row.get("error", "") or "").strip()
    if err:
        lines.append("-" * 96)
        lines.append("Error:")
        lines.append(_wrap(err, wrap_width))
    lines.append("=" * 96)
    return "\n".join(lines)


def dump_all_topic_cards(
    df: pd.DataFrame,
    out_txt: Path,
    *,
    wrap_width: int = 88,
    k_terms_preview: int = 18,
    k_keywords_full: int = 30,
) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            card = format_topic_card(
                row,
                wrap_width=wrap_width,
                k_terms_preview=k_terms_preview,
                k_keywords_full=k_keywords_full,
            )
            f.write(card)
            f.write("\n\n")


# -----------------------
# summary output
# -----------------------
def make_summary_df(
    df: pd.DataFrame,
    *,
    k_keywords_preview: int = 6,
    k_terms_preview: int = 10,
    wrap_width: int = 70,
) -> pd.DataFrame:
    # parse keyword lists once
    hi_lists = df.get("high_keywords", pd.Series([""] * len(df))).apply(_parse_maybe_list)
    lo_lists = df.get("low_keywords", pd.Series([""] * len(df))).apply(_parse_maybe_list)

    summary = pd.DataFrame({
        "topic": df.get("topic"),
        "axis_label": df.get("axis_label"),
        "high_pole_label": df.get("high_pole_label"),
        "low_pole_label": df.get("low_pole_label"),
        "high_kw": hi_lists.apply(lambda xs: _preview_list(xs, k=k_keywords_preview)),
        "low_kw": lo_lists.apply(lambda xs: _preview_list(xs, k=k_keywords_preview)),
        "confidence": df.get("confidence"),
        "quality": df.get("quality"),
        "pos_terms": df.get("positive_terms", "").apply(lambda s: _preview_terms(s, k=k_terms_preview)),
        "neg_terms": df.get("negative_terms", "").apply(lambda s: _preview_terms(s, k=k_terms_preview)),
    })

    # wrap some long text columns to keep the summary readable in a .txt
    for col in ["axis_label", "high_pole_label", "low_pole_label"]:
        if col in summary.columns:
            summary[col] = summary[col].apply(lambda x: _wrap(x, wrap_width))

    return summary


def dump_summary_table(
    summary_df: pd.DataFrame,
    out_txt: Path,
    *,
    max_colwidth: int = 120,
    display_width: int = 200,
) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.max_colwidth", max_colwidth, "display.width", display_width):
        table_str = summary_df.to_string(index=False)

    with out_txt.open("w", encoding="utf-8") as f:
        f.write(table_str)
        f.write("\n")


# -----------------------
# CLI
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Dump GPT topic-label cards and a compact summary to text files.")
    ap.add_argument("--tsv", required=True, help="Path to topics_labeled_gpt.tsv")
    ap.add_argument("--out_cards", default=None, help="Output cards .txt (default: <tsv>.cards.txt)")
    ap.add_argument("--out_summary", default=None, help="Output summary .txt (default: <tsv>.summary.txt)")
    ap.add_argument("--wrap_cards", type=int, default=88)
    ap.add_argument("--wrap_summary", type=int, default=70)
    ap.add_argument("--k_terms_cards", type=int, default=18)
    ap.add_argument("--k_kw_cards", type=int, default=30)
    ap.add_argument("--k_kw_summary", type=int, default=6)
    ap.add_argument("--k_terms_summary", type=int, default=10)
    args = ap.parse_args()

    tsv = Path(args.tsv)
    if not tsv.exists():
        raise SystemExit(f"TSV not found: {tsv}")

    out_cards = Path(args.out_cards) if args.out_cards else tsv.with_suffix(".cards.txt")
    out_summary = Path(args.out_summary) if args.out_summary else tsv.with_suffix(".summary.txt")

    df = load_topics_gpt(tsv)

    dump_all_topic_cards(
        df,
        out_cards,
        wrap_width=args.wrap_cards,
        k_terms_preview=args.k_terms_cards,
        k_keywords_full=args.k_kw_cards,
    )

    summary_df = make_summary_df(
        df,
        k_keywords_preview=args.k_kw_summary,
        k_terms_preview=args.k_terms_summary,
        wrap_width=args.wrap_summary,
    )
    dump_summary_table(summary_df, out_summary)

    print(f"Wrote cards   -> {out_cards}")
    print(f"Wrote summary -> {out_summary}")
    print(f"Topics: {len(df)}")


if __name__ == "__main__":
    main()