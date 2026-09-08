#!/usr/bin/env python3
# Encode document embeddings from a TSV/CSV(.gz) with a configurable SentenceTransformer.
# Saves: <out_prefix>.npy (embeddings), <out_prefix>.parquet (row metadata).

from __future__ import annotations
import os
import sys
import gzip
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Set CPU threading knobs BEFORE importing torch/numpy heavy ops
os.environ.setdefault("OMP_NUM_THREADS", "14")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "14")
os.environ.setdefault("MKL_NUM_THREADS", "14")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "14")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))

from sentence_transformers import SentenceTransformer


def human(n):
    return f"{n:,}"


def load_frame(path: Path, sep: str | None = None) -> pd.DataFrame:
    """Load TSV/CSV, gz or not. Auto-detect separator if not given."""
    ext = path.suffix.lower()
    is_gz = ext == ".gz"
    stem_ext = path.with_suffix("") if is_gz else path
    if sep is None:
        sep = "\t" if stem_ext.suffix.lower() in {".tsv", ".tab"} else ","
    opener = gzip.open if is_gz else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return pd.read_csv(f, sep=sep)


def build_text_series(df: pd.DataFrame,
                      text_col: str,
                      title_col: str | None = None,
                      concat_title: bool = False,
                      max_chars: int | None = None) -> pd.Series:
    """Return a clean text series for encoding."""
    if concat_title and title_col and title_col in df.columns:
        text = (
            df[title_col].fillna("").astype(str).str.strip() + ". " +
            df[text_col].fillna("").astype(str)
        )
    else:
        text = df[text_col].fillna("").astype(str)

    # normalize whitespace
    text = text.str.replace(r"\s+", " ", regex=True).str.strip()

    # optional truncation
    if max_chars is not None:
        text = text.str.slice(0, max_chars)

    return text


def main():
    ap = argparse.ArgumentParser(
        description="Encode embeddings from a TSV/CSV(.gz) with SentenceTransformers."
    )
    ap.add_argument("--input", required=True,
                    help="Path to input (.tsv[.gz] or .csv[.gz]).")
    ap.add_argument("--out-prefix", required=True,
                    help="Output prefix (no extension).")
    ap.add_argument("--text-col", default="article_text",
                    help="Text column to encode (default: article_text).")
    ap.add_argument("--title-col", default="title",
                    help="Title column (if using --concat-title).")
    ap.add_argument("--concat-title", action="store_true",
                    help="Prepend title + '. ' to text before encoding.")
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2",
                    help="SentenceTransformer model name or path (default: all-mpnet-base-v2).")
    ap.add_argument("--batch-size", type=int, default=64,
                    help="Encoding batch size (default 64).")
    ap.add_argument("--max-chars", type=int, default=None,
                    help="Truncate text to first N chars (optional).")
    ap.add_argument("--normalize", action="store_true",
                    help="L2-normalize embeddings.")
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"],
                    help="Force device. Default: auto (cuda if available).")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # 1) Load
    df = load_frame(in_path)
    if args.text_col not in df.columns:
        sys.exit(f"[ERROR] text column '{args.text_col}' not found. "
                 f"Available: {list(df.columns)}")

    # Keep some metadata for alignment
    meta_cols = [c for c in ["id", "year", args.text_col, args.title_col,
                             "source_type", "pub_province"] if c in df.columns]
    meta = df[meta_cols].copy()

    # 2) Build text series
    text = build_text_series(
        df,
        text_col=args.text_col,
        title_col=args.title_col,
        concat_title=args.concat_title,
        max_chars=args.max_chars
    )

    # Drop rows with empty text after cleaning
    non_empty = text.str.len() > 0
    if not non_empty.all():
        dropped = (~non_empty).sum()
        print(f"[WARN] Dropping {human(dropped)} empty-text rows.")
        text = text[non_empty]
        meta = meta.loc[text.index]
    text_list = text.tolist()

    # 3) Model & device
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading model: {args.model} on device: {device}")

    if device == "cuda":
        try:
            torch.set_float32_matmul_precision("high")  # PyTorch ≥ 2.0
        except Exception:
            pass

    model = SentenceTransformer(args.model, device=device)

    # 4) Encode
    print(f"[INFO] Encoding {human(len(text_list))} documents (batch={args.batch_size}) …")
    embeddings = model.encode(
        text_list,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=args.normalize  # optional L2-normalize
    )
    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    # 5) Save: .npy for embeddings, .parquet for row metadata (keeps index for alignment)
    emb_path = out_prefix.with_suffix(".npy")
    meta_path = out_prefix.with_suffix(".parquet")

    # Align meta index (so rows match embeddings)
    meta = meta.reset_index(drop=True)
    np.save(emb_path, embeddings)
    meta.to_parquet(meta_path, index=False)

    print(f"[OK] Saved embeddings: {emb_path} ({embeddings.dtype}, {embeddings.shape})")
    print(f"[OK] Saved metadata  : {meta_path} (rows={human(len(meta))})")


if __name__ == "__main__":
    main()
