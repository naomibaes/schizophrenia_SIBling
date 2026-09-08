from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def top_terms(s: str, k: int = 8) -> str:
    if pd.isna(s) or s is None:
        return ""
    parts = [t.strip() for t in str(s).split(",") if t.strip()]
    return ", ".join(parts[:k])


def export_s3(
    in_dir: str | Path,
    out_dir: str | Path,
    target: str,
    *,
    year_min: int = 1985,
    year_max: int = 2025,
    top_k: int = 10,
):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_path = in_dir / "s3_bin_timeseries.tsv"
    topics_path = in_dir / "topics.tsv"

    if not ts_path.exists():
        raise FileNotFoundError(f"Missing file: {ts_path}")
    if not topics_path.exists():
        raise FileNotFoundError(f"Missing file: {topics_path}")

    # ---- load ----
    df = pd.read_csv(ts_path, sep="\t")
    topics = pd.read_csv(topics_path, sep="\t")

    # sanity
    comp_cols = [c for c in df.columns if c.startswith("comp_")]
    if not comp_cols:
        raise ValueError(f"No comp_* columns found in {ts_path}. Columns: {list(df.columns)}")

    required_cols = {"bin", "year_start", "year_end", "year_center", "n_docs"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {ts_path}: {sorted(missing)}")

    # ---- year filter ----
    df = df[(df["year_start"] >= year_min) & (df["year_end"] <= year_max)].copy()

    # ---- totals/averages for docs ----
    total_docs = int(df["n_docs"].sum())
    avg_docs = float(df["n_docs"].mean()) if len(df) else 0.0
    print(f"[{target}] bins={len(df)} | total_docs={total_docs:,} | avg_docs_per_bin={avg_docs:,.1f}")

    # ---- wide -> long ----
    id_cols = ["bin", "year_start", "year_end", "year_center", "n_docs"]
    df_long = df.melt(
        id_vars=id_cols,
        value_vars=comp_cols,
        var_name="comp",
        value_name="score",
    )
    df_long["topic"] = pd.to_numeric(
        df_long["comp"].str.replace("comp_", "", regex=False),
        errors="coerce",
    ).astype("Int64")
    df_long["target"] = target

    # ---- merge topic labels ----
    topics = topics.copy()

    for col in ["topic", "positive_terms", "negative_terms"]:
        if col not in topics.columns:
            raise ValueError(f"Missing column '{col}' in {topics_path}. Columns: {list(topics.columns)}")

    topics["pos_top"] = topics["positive_terms"].apply(lambda x: top_terms(x, k=top_k))
    topics["neg_top"] = topics["negative_terms"].apply(lambda x: top_terms(x, k=top_k))

    df_long = df_long.merge(
        topics[["topic", "positive_terms", "negative_terms", "pos_top", "neg_top"]],
        on="topic",
        how="left",
    )

    def _label_row(r) -> str:
        pos = r.get("pos_top") if pd.notna(r.get("pos_top")) else ""
        neg = r.get("neg_top") if pd.notna(r.get("neg_top")) else ""
        return f"{int(r['topic'])}: {pos}  ↔  {neg}" if pd.notna(r["topic"]) else "NA"

    df_long["topic_label"] = df_long.apply(_label_row, axis=1)

    # ---- topic-level summary ----
    def slope(g: pd.DataFrame) -> float:
        if g["year_center"].nunique() < 2:
            return float("nan")
        gg = g.dropna(subset=["year_center", "score"])
        if gg["year_center"].nunique() < 2:
            return float("nan")
        return float(np.polyfit(gg["year_center"], gg["score"], 1)[0])

    topic_summary = (
        df_long.groupby(["target", "topic"], as_index=False)
        .agg(
            mean=("score", "mean"),
            std=("score", "std"),
            min=("score", "min"),
            max=("score", "max"),
        )
    )
    topic_summary["range"] = topic_summary["max"] - topic_summary["min"]

    slopes = (
        df_long.groupby(["target", "topic"])
        .apply(slope)
        .reset_index(name="slope_per_year")
    )

    topic_summary = topic_summary.merge(slopes, on=["target", "topic"], how="left")
    topic_summary = topic_summary.merge(topics[["topic", "pos_top", "neg_top"]], on="topic", how="left")
    topic_summary = topic_summary.sort_values(["target", "range"], ascending=[True, False])

    # ---- save ----
    long_out = out_dir / f"s3_master_long_{target}_{year_min}_{year_max}.csv"
    summ_out = out_dir / f"s3_topic_summary_{target}_{year_min}_{year_max}.csv"

    df_long.to_csv(long_out, index=False)
    topic_summary.to_csv(summ_out, index=False)

    print(f"[OK] wrote -> {long_out}")
    print(f"[OK] wrote -> {summ_out}")

    return df_long, topic_summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export S3 (Semantic Signal Separation) outputs to long-format + topic summary CSVs."
    )

    # Single-run args
    p.add_argument("--in_dir", type=str, help="Input directory containing s3_bin_timeseries.tsv and topics.tsv.")
    p.add_argument("--out_dir", type=str, help="Output directory for exported CSVs.")
    p.add_argument("--target", type=str, help="Target label used in outputs (e.g., schizophrenia).")

    # Batch-run convenience
    p.add_argument(
        "--base_dir",
        type=str,
        help="Base directory containing per-target folders (e.g., .../minilm). Used with --targets.",
    )
    p.add_argument(
        "--targets",
        nargs="+",
        help="One or more targets to run in batch mode (e.g., schizophrenia schizophrenic).",
    )

    # Common options
    p.add_argument("--year_min", type=int, default=1985, help="Minimum year_start to include (default: 1985).")
    p.add_argument("--year_max", type=int, default=2025, help="Maximum year_end to include (default: 2025).")
    p.add_argument("--top_k", type=int, default=10, help="How many top terms to keep for pos/neg labels (default: 10).")

    return p


def main() -> int:
    args = build_argparser().parse_args()

    # Batch mode: expects TSVs in <base_dir>/<target>/
    if args.targets:
        if not args.base_dir:
            raise SystemExit("ERROR: --base_dir is required when using --targets.")
        if not args.out_dir:
            raise SystemExit("ERROR: --out_dir is required when using --targets.")

        base = Path(args.base_dir)
        for t in args.targets:
            in_dir = base / t
            export_s3(
                in_dir=in_dir,
                out_dir=args.out_dir,
                target=t,
                year_min=args.year_min,
                year_max=args.year_max,
                top_k=args.top_k,
            )
        return 0

    # Single mode
    if not (args.in_dir and args.out_dir and args.target):
        raise SystemExit(
            "ERROR: Provide --in_dir --out_dir --target (single mode), OR --base_dir --out_dir --targets ... (batch mode)."
        )

    export_s3(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        target=args.target,
        year_min=args.year_min,
        year_max=args.year_max,
        top_k=args.top_k,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())