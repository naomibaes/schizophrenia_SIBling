#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


# -----------------------------
# Robust IO helpers
# -----------------------------
def _read_table(path: Path) -> pd.DataFrame:
    """
    Reads .tsv/.csv robustly. Tries tab first; falls back to comma.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",", dtype=str, keep_default_na=False)

    df.columns = [c.strip() for c in df.columns]
    return df


def _split_terms(cell: Any, *, max_n: Optional[int] = None) -> List[str]:
    """
    Splits a "term list" cell into a list[str].

    Handles:
    - comma-separated: "a, b, c"
    - JSON-ish list: ["a","b"]
    - python-ish list: ['a','b']
    """
    if cell is None:
        return []
    s = str(cell).strip()
    if not s:
        return []

    # Try JSON list
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                out = [str(x).strip() for x in arr if str(x).strip()]
                return out[:max_n] if max_n else out
        except Exception:
            pass

    # Remove wrapping quotes
    s = s.strip().strip('"').strip("'")

    # Comma-split
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return parts[:max_n] if max_n else parts


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


# -----------------------------
# Excerpting (give GPT better evidence)
# -----------------------------
def _find_first_term_span(text: str, terms: List[str]) -> Optional[Tuple[int, int, str]]:
    """
    Returns (start, end, matched_term) for the earliest match of any term.
    """
    if not text or not terms:
        return None

    # Prefer longer terms first, but we still return earliest occurrence overall
    terms_sorted = sorted({t.strip() for t in terms if t.strip()}, key=len, reverse=True)
    if not terms_sorted:
        return None

    best: Optional[Tuple[int, int, str]] = None
    for term in terms_sorted:
        # Allow spaces; be lenient on word boundaries for multiword
        pat = re.escape(term)
        # If term looks like a single word, add word boundaries to reduce substring matches
        if " " not in term and "_" not in term:
            pat = r"\b" + pat + r"\b"
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            cand = (m.start(), m.end(), term)
            if best is None or cand[0] < best[0]:
                best = cand
    return best


def _excerpt_centered(
    text: Any,
    *,
    focus_terms: List[str],
    max_chars: int,
) -> str:
    """
    Returns an excerpt of length ~max_chars, centered around first occurrence
    of any focus term. Falls back to doc start if no term is found.
    """
    s = _norm_ws("" if text is None else str(text))
    if not s:
        return ""

    if max_chars <= 0 or len(s) <= max_chars:
        return s

    span = _find_first_term_span(s, focus_terms)
    if span is None:
        # fallback: beginning
        return s[:max_chars].rstrip() + "…"

    start, end, _term = span
    center = (start + end) // 2
    half = max_chars // 2
    lo = max(0, center - half)
    hi = min(len(s), lo + max_chars)

    # Adjust lo if we hit the end
    lo = max(0, hi - max_chars)

    excerpt = s[lo:hi].strip()

    # Add ellipses if cut
    if lo > 0:
        excerpt = "…" + excerpt
    if hi < len(s):
        excerpt = excerpt + "…"
    return excerpt


# -----------------------------
# LLM Client (OpenAI-compatible; TDM may return str)
# -----------------------------
class OpenAICompatClient:
    def __init__(self, api_key: str, base_url: str):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "openai package not available in this Python environment.\n"
                "In a notebook, install into the kernel env with:\n"
                "  !{sys.executable} -m pip install -U openai\n"
            ) from e

        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        resp = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # TDM quirk: sometimes resp is already a plain string (content)
        if isinstance(resp, str):
            return resp

        # Some SDKs/proxies return dict-like
        if isinstance(resp, dict):
            try:
                return resp["choices"][0]["message"]["content"]
            except Exception:
                return str(resp)

        # Standard OpenAI response object
        try:
            return resp.choices[0].message.content
        except Exception:
            return str(resp)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _coerce_json(text: str) -> Dict[str, Any]:
    """
    Parse JSON. If there's extra text, extract the first {...} block.
    """
    t = (text or "").strip()
    if not t:
        raise ValueError("Empty response")

    # Direct parse
    try:
        return json.loads(t)
    except Exception:
        pass

    # Extract JSON object
    m = _JSON_RE.search(t)
    if m:
        return json.loads(m.group(0))

    raise ValueError(f"Could not find JSON object in response. Raw: {t[:200]!r}")


# -----------------------------
# Prompting
# -----------------------------
def build_prompt(
    *,
    topic_id: int,
    pos_terms: List[str],
    neg_terms: List[str],
    high_examples: List[Tuple[Any, float, str]],
    low_examples: List[Tuple[Any, float, str]],
) -> List[Dict[str, str]]:
    system = (
        "You label semantic axes/topics for a social-science / NLP paper.\n"
        "You will receive:\n"
        "1) two term lists (positive pole vs negative pole)\n"
        "2) short excerpts from high-scoring documents (positive pole)\n"
        "3) short excerpts from low-scoring documents (negative pole)\n\n"
        "Constraints:\n"
        "- Prefer ABSTRACT topical labels, not labels based on people/places/outlets.\n"
        "- If the axis looks noisy or mixed, say so and set quality accordingly.\n"
        "- Return ONLY a single JSON object, with no extra text.\n"
    )

    def fmt_examples(exs: List[Tuple[Any, float, str]]) -> str:
        lines: List[str] = []
        for yr, score, snip in exs:
            lines.append(f"- year={yr} score={score:.4f}: {snip}")
        return "\n".join(lines) if lines else "(none)"

    user = (
        f"Topic/axis id: {topic_id}\n\n"
        f"Positive-pole terms (strongest associated): {', '.join(pos_terms)}\n"
        f"Negative-pole terms (strongest associated): {', '.join(neg_terms)}\n\n"
        "High-score document excerpts (positive pole):\n"
        f"{fmt_examples(high_examples)}\n\n"
        "Low-score document excerpts (negative pole):\n"
        f"{fmt_examples(low_examples)}\n\n"
        "Task: Produce a JSON object with keys:\n"
        "- axis_label: short axis name (3–8 words)\n"
        "- high_pole_label: short label for positive pole\n"
        "- low_pole_label: short label for negative pole\n"
        "- high_keywords: list of 4–8 keywords/phrases (no people/place names)\n"
        "- low_keywords: list of 4–8 keywords/phrases (no people/place names)\n"
        "- notes: 1–3 sentences justifying the labels using the terms+excerpts\n"
        "- confidence: number in [0,1]\n"
        "- quality: one of [\"coherent\",\"mixed\",\"artifact\"]\n"
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# -----------------------------
# Example selection
# -----------------------------
def _pick_indices_diverse_years(
    scores: np.ndarray,
    years: List[Any],
    *,
    k: int,
    prefer_high: bool,
    pool: int = 250,
) -> List[int]:
    """
    Pick k indices from top/bottom `pool`, spread across years if possible.
    """
    n = len(scores)
    if n == 0:
        return []

    # Sort by score
    order = np.argsort(scores)
    cand = order[-pool:] if prefer_high else order[:pool]
    cand = list(map(int, cand))

    # Sort candidates by year then score (stable-ish)
    cand_sorted = sorted(
        cand,
        key=lambda i: (str(years[i]), -scores[i] if prefer_high else scores[i]),
    )

    if len(cand_sorted) <= k:
        return cand_sorted

    # Evenly sample across the year-sorted list
    picks = []
    for pos in np.linspace(0, len(cand_sorted) - 1, num=k):
        picks.append(cand_sorted[int(round(pos))])

    # Deduplicate while preserving order; then backfill
    seen = set()
    out: List[int] = []
    for i in picks:
        if i not in seen:
            out.append(i)
            seen.add(i)

    if len(out) < k:
        for i in cand_sorted:
            if i not in seen:
                out.append(i)
                seen.add(i)
            if len(out) >= k:
                break

    return out[:k]


def build_examples(
    df_docs: pd.DataFrame,
    topic_scores: np.ndarray,
    *,
    year_col: str,
    text_col: str,
    pos_terms: List[str],
    neg_terms: List[str],
    examples_per_side: int,
    max_example_chars: int,
    diversify_years: bool,
) -> Tuple[List[Tuple[Any, float, str]], List[Tuple[Any, float, str]]]:
    years = df_docs[year_col].tolist()

    if diversify_years:
        hi_idx = _pick_indices_diverse_years(topic_scores, years, k=examples_per_side, prefer_high=True)
        lo_idx = _pick_indices_diverse_years(topic_scores, years, k=examples_per_side, prefer_high=False)
    else:
        order = np.argsort(topic_scores)
        hi_idx = list(map(int, order[-examples_per_side:][::-1]))
        lo_idx = list(map(int, order[:examples_per_side]))

    high_examples: List[Tuple[Any, float, str]] = []
    low_examples: List[Tuple[Any, float, str]] = []

    for i in hi_idx:
        yr = df_docs.iloc[i][year_col]
        score = float(topic_scores[i])
        txt = df_docs.iloc[i][text_col]
        snip = _excerpt_centered(txt, focus_terms=pos_terms, max_chars=max_example_chars)
        high_examples.append((yr, score, snip))

    for i in lo_idx:
        yr = df_docs.iloc[i][year_col]
        score = float(topic_scores[i])
        txt = df_docs.iloc[i][text_col]
        snip = _excerpt_centered(txt, focus_terms=neg_terms, max_chars=max_example_chars)
        low_examples.append((yr, score, snip))

    return high_examples, low_examples


# -----------------------------
# Main
# -----------------------------
@dataclass
class Args:
    topics_tsv: Path
    doc_topic_npy: Path
    input_tsv: Path
    text_col: str
    year_col: str
    token_path: Path
    base_url: str
    model: str
    temperature: float
    examples_per_side: int
    max_example_chars: int
    max_out_tokens: int
    out_tsv: Path
    diversify_years: bool
    sleep_s: float
    max_topics: Optional[int]
    seed: int


def parse_args() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--topics_tsv", type=Path, required=True)
    p.add_argument("--doc_topic_npy", type=Path, required=True)
    p.add_argument("--input_tsv", type=Path, required=True)
    p.add_argument("--text_col", type=str, default="article_text")
    p.add_argument("--year_col", type=str, default="year")

    p.add_argument("--token_path", type=Path, required=True)
    p.add_argument("--base_url", type=str, required=True)
    p.add_argument("--model", type=str, default="gpt_4o_mini")
    p.add_argument("--temperature", type=float, default=0.2)

    p.add_argument("--examples_per_side", type=int, default=8)
    p.add_argument("--max_example_chars", type=int, default=600)
    p.add_argument("--max_out_tokens", type=int, default=350)

    p.add_argument("--out_tsv", type=Path, required=True)

    p.add_argument("--diversify_years", action="store_true", help="Spread examples across years (recommended).")
    p.add_argument("--sleep_s", type=float, default=0.2, help="Sleep between calls (seconds).")
    p.add_argument("--max_topics", type=int, default=None, help="Limit number of topics for quick tests.")
    p.add_argument("--seed", type=int, default=0)

    a = p.parse_args()
    return Args(
        topics_tsv=a.topics_tsv,
        doc_topic_npy=a.doc_topic_npy,
        input_tsv=a.input_tsv,
        text_col=a.text_col,
        year_col=a.year_col,
        token_path=a.token_path,
        base_url=a.base_url,
        model=a.model,
        temperature=a.temperature,
        examples_per_side=a.examples_per_side,
        max_example_chars=a.max_example_chars,
        max_out_tokens=a.max_out_tokens,
        out_tsv=a.out_tsv,
        diversify_years=bool(a.diversify_years),
        sleep_s=float(a.sleep_s),
        max_topics=a.max_topics,
        seed=int(a.seed),
    )


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    topics_df = _read_table(args.topics_tsv)
    docs_df = _read_table(args.input_tsv)

    if args.text_col not in docs_df.columns:
        raise KeyError(f"text_col={args.text_col!r} not found in input TSV columns: {list(docs_df.columns)[:20]}")
    if args.year_col not in docs_df.columns:
        raise KeyError(f"year_col={args.year_col!r} not found in input TSV columns: {list(docs_df.columns)[:20]}")

    doc_topic = np.load(args.doc_topic_npy)
    if doc_topic.ndim != 2:
        raise ValueError(f"doc_topic.npy must be 2D, got shape {doc_topic.shape}")

    n_docs, n_topics = doc_topic.shape
    if len(docs_df) != n_docs:
        raise ValueError(
            f"doc_topic rows ({n_docs}) must align with input_tsv rows ({len(docs_df)}). "
            "These must be in the exact same order."
        )

    # Identify topic id column
    topic_id_col = "topic" if "topic" in topics_df.columns else None
    if topic_id_col is None:
        raise KeyError("topics.tsv must contain a 'topic' column with topic ids (0..K-1).")

    pos_col = "positive_terms" if "positive_terms" in topics_df.columns else None
    neg_col = "negative_terms" if "negative_terms" in topics_df.columns else None
    if pos_col is None or neg_col is None:
        raise KeyError("topics.tsv must contain columns: 'positive_terms' and 'negative_terms'.")

    # Load existing output to resume/skip
    done_topics: set[int] = set()
    if args.out_tsv.exists():
        try:
            existing = _read_table(args.out_tsv)
            if "topic" in existing.columns:
                done_topics = {int(x) for x in existing["topic"].tolist() if str(x).strip().isdigit()}
        except Exception:
            done_topics = set()

    # Token / key
    if not args.token_path.exists():
        raise FileNotFoundError(f"token_path not found: {args.token_path}")
    api_key = args.token_path.read_text().strip()

    client = OpenAICompatClient(api_key=api_key, base_url=args.base_url)

    out_rows: List[Dict[str, Any]] = []
    wrote_header = False

    # If file exists, we will append without rewriting header; else write header on first flush
    if args.out_tsv.exists():
        wrote_header = True

    # Iterate topics
    topics_iter = topics_df.itertuples(index=False)
    count = 0
    for row in topics_iter:
        topic_id = int(getattr(row, topic_id_col))
        if topic_id in done_topics:
            continue

        if args.max_topics is not None and count >= args.max_topics:
            break

        if topic_id < 0 or topic_id >= n_topics:
            print(f"[WARN] topic id {topic_id} out of range for doc_topic shape {doc_topic.shape}; skipping.")
            continue

        pos_terms = _split_terms(getattr(row, pos_col), max_n=25)
        neg_terms = _split_terms(getattr(row, neg_col), max_n=25)

        scores = doc_topic[:, topic_id].astype(float)

        high_ex, low_ex = build_examples(
            docs_df,
            scores,
            year_col=args.year_col,
            text_col=args.text_col,
            pos_terms=pos_terms,
            neg_terms=neg_terms,
            examples_per_side=args.examples_per_side,
            max_example_chars=args.max_example_chars,
            diversify_years=args.diversify_years,
        )

        messages = build_prompt(
            topic_id=topic_id,
            pos_terms=pos_terms,
            neg_terms=neg_terms,
            high_examples=high_ex,
            low_examples=low_ex,
        )

        raw = ""
        parsed: Dict[str, Any] = {}
        err = ""

        # call + retry once if JSON fails
        for attempt in range(2):
            try:
                raw = client.chat(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    max_tokens=args.max_out_tokens,
                )
                parsed = _coerce_json(raw)
                err = ""
                break
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                # strengthen instruction and retry
                messages = [
                    messages[0],
                    {
                        "role": "user",
                        "content": messages[1]["content"]
                        + "\n\nIMPORTANT: Your response MUST be valid JSON only. No prose, no code fences.",
                    },
                ]

        out = {
            "topic": topic_id,
            "model": args.model,
            "temperature": args.temperature,
            "axis_label": parsed.get("axis_label", ""),
            "high_pole_label": parsed.get("high_pole_label", ""),
            "low_pole_label": parsed.get("low_pole_label", ""),
            "high_keywords": json.dumps(parsed.get("high_keywords", []), ensure_ascii=False),
            "low_keywords": json.dumps(parsed.get("low_keywords", []), ensure_ascii=False),
            "notes": parsed.get("notes", ""),
            "confidence": parsed.get("confidence", ""),
            "quality": parsed.get("quality", ""),
            "error": err,
            "raw_response": raw,
            "positive_terms": ", ".join(pos_terms),
            "negative_terms": ", ".join(neg_terms),
        }
        out_rows.append(out)

        # flush every topic (safe for long runs)
        out_df = pd.DataFrame(out_rows)
        out_df.to_csv(args.out_tsv, sep="\t", index=False, mode="a", header=not wrote_header)
        wrote_header = True
        out_rows = []

        if err:
            print(f"[FAIL] labeled topic {topic_id} -> {args.out_tsv} ({err})")
        else:
            print(f"[OK] labeled topic {topic_id} -> {args.out_tsv}")

        count += 1
        if args.sleep_s > 0:
            time.sleep(args.sleep_s)

    print("[DONE]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())