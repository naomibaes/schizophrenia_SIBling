# 0) install (only once)
# pip install --upgrade turftopic sentence-transformers plotly

from pathlib import Path
from datetime import datetime
import gzip
import pandas as pd
from turftopic import SemanticSignalSeparation

IN_PATH = Path("../input/TEST_schizo_by_ids_decades_1980_2025_SAMPLE_3000_per_decade.tsv.gz")
TEXT_COL = "article_text"
YEAR_COL = "year"

# --- CPU parallelism knobs (set BEFORE importing numpy/torch/sklearn) ---
import os
os.environ["OMP_NUM_THREADS"] = "14"        # OpenMP (NumPy / sklearn)
os.environ["OPENBLAS_NUM_THREADS"] = "14"   # if using OpenBLAS
os.environ["MKL_NUM_THREADS"] = "14"        # if using MKL
os.environ["NUMEXPR_NUM_THREADS"] = "14"
os.environ["TOKENIZERS_PARALLELISM"] = "true"  # HuggingFace tokenizers (Rust)

# Optional: keep logs quieter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# After env vars, import libs
import torch
torch.set_num_threads(14)  # PyTorch CPU kernels

# -----------------------
# 1) Load data
# -----------------------
with gzip.open(IN_PATH, "rt", encoding="utf-8") as f:
    df = pd.read_csv(f, sep="\t", usecols=[TEXT_COL, YEAR_COL])

# Basic hygiene
df = df.dropna(subset=[TEXT_COL, YEAR_COL]).copy()
df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce").astype("Int64")
df = df.dropna(subset=[YEAR_COL]).copy()
df[YEAR_COL] = df[YEAR_COL].astype(int)

corpus = df[TEXT_COL].astype(str).tolist()
timestamps = [datetime(int(y), 6, 15) for y in df[YEAR_COL]]  # one datetime per article

print(f"Loaded {len(corpus):,} docs; years: {df[YEAR_COL].min()}–{df[YEAR_COL].max()}")

# -----------------------
# 2) Static S³ (global topics)
# -----------------------
N_COMPONENTS = 50  # try 40/50/60
model = SemanticSignalSeparation(
    n_components=N_COMPONENTS,
    feature_importance="combined",   # 'axial', 'angular', or 'combined'
    # encoder="sentence-transformers/all-mpnet-base-v2",  # optional: stronger encoder than default MiniLM
    random_state=42
)

model.fit(corpus)
print(f"\nStatic S³ fitted with K={N_COMPONENTS}.")

# Show top terms (both ends of each axis)
model.print_topics(top_k=15)

from datetime import datetime

# -----------------------
# 3) Dynamic S³ (topics over time) — robust decade bins + axial
# -----------------------

# Build explicit decade bin edges (left-closed, right-open), last edge inclusive
DECADE_EDGES = [
    datetime(1980, 1, 1),
    datetime(1990, 1, 1),
    datetime(2000, 1, 1),
    datetime(2010, 1, 1),
    datetime(2020, 1, 1),
    datetime(2026, 1, 1),  # include 2025 by making the right edge 2026-01-01
]

# Quick sanity: check bin counts to avoid empty slices
yr = df[YEAR_COL].values
cuts = pd.cut(yr, bins=[1980, 1990, 2000, 2010, 2020, 2026], right=False, include_lowest=True)
counts = pd.Series(cuts).value_counts().sort_index()
print("\n[Dynamic bins] per-decade counts:")
print(counts.to_string())

if (counts == 0).any():
    raise ValueError("Empty time bin detected. Adjust bin edges or sampling before running fit_dynamic.")

# Use axial importance for dynamic to avoid angular NaN path
dyn = SemanticSignalSeparation(
    n_components=N_COMPONENTS,
    feature_importance="axial",
    random_state=42
).fit_dynamic(corpus, timestamps=timestamps, bins=DECADE_EDGES)

# Optional: If you still want combined afterwards and it's stable, you can re-estimate:
# dyn.estimate_components("combined")

_ = dyn.plot_topics_over_time()

# -----------------------
# 4) Export topic words (robust across Turftopic versions)
# -----------------------
# Collect +/- terms for each component into a dataframe
# -----------------------

import numpy as np
import pandas as pd

# Get vocab and component weights (topics x |vocab|)
try:
    vocab = model.get_vocab()            # preferred
except AttributeError:
    vocab = model.vocab_                 # fallback

components = model.components_           # shape: (n_topics, vocab_size)

TOPK = 20
rows = []
for k in range(components.shape[0]):
    w = components[k]

    # Top + and top − terms by weight
    top_pos_idx = np.argsort(w)[-TOPK:][::-1]
    top_neg_idx = np.argsort(w)[:TOPK]

    pos_terms = [vocab[i] for i in top_pos_idx]
    neg_terms = [vocab[i] for i in top_neg_idx]
    pos_scores = [float(w[i]) for i in top_pos_idx]
    neg_scores = [float(w[i]) for i in top_neg_idx]

    rows.append({
        "topic": k,
        "positive_top20": ", ".join(pos_terms),
        "negative_top20": ", ".join(neg_terms),
        "positive_terms_with_scores": "; ".join(f"{t}:{s:.4f}" for t, s in zip(pos_terms, pos_scores)),
        "negative_terms_with_scores": "; ".join(f"{t}:{s:.4f}" for t, s in zip(neg_terms, neg_scores)),
    })

topics_df = pd.DataFrame(rows)
Path("output").mkdir(parents=True, exist_ok=True)
topics_df.to_csv("output/s3_topics_static_top20.csv", index=False)
print("Saved: output/s3_topics_static_top20.csv")

