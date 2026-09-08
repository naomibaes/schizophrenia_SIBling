#!/usr/bin/env python3
"""
Calculate frequency-balanced annual Breadth scores.

For each eligible year:
1. Randomly sample N sentence embeddings without replacement.
2. Calculate one Breadth score.
3. Restore the complete annual sentence pool.
4. Repeat the procedure R times.
5. Average the R Breadth scores to obtain the annual estimate.
6. Calculate the standard error across the R scores and a t-based
   uncertainty interval around their mean.

Years containing fewer than N valid, non-zero embeddings are excluded.
"""

from __future__ import annotations

import argparse
import math
import re
import zlib
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import t


# Expects filenames ending in, for example:
# narcissism_raw-sentences_us_Newsstream_1985_XLL.txt
YEAR_RE = re.compile(
    r"(?P<year>\d{4})_XLL\.txt$",
    re.IGNORECASE,
)


def find_files_by_year(
    root: Path,
    start_year: Optional[int],
    end_year: Optional[int],
) -> dict[int, list[Path]]:
    """Find all *_XLL.txt files and group them by year."""

    groups: dict[int, list[Path]] = {}

    for path in sorted(root.rglob("*_XLL.txt")):
        if not path.is_file():
            continue

        match = YEAR_RE.search(path.name)

        if match is None:
            print(
                f"Skipping unrecognised filename: {path.name}"
            )
            continue

        year = int(match.group("year"))

        if start_year is not None and year < start_year:
            continue

        if end_year is not None and year > end_year:
            continue

        groups.setdefault(year, []).append(path)

    return groups


def parse_vector(
    line: str,
    expected_dimension: Optional[int],
) -> Optional[np.ndarray]:
    """Parse one whitespace-separated embedding vector."""

    line = line.strip()

    if not line:
        return None

    vector = np.fromstring(
        line,
        sep=" ",
        dtype=np.float32,
    )

    if vector.size == 0:
        return None

    if (
        expected_dimension is not None
        and vector.size != expected_dimension
    ):
        return None

    if not np.all(np.isfinite(vector)):
        return None

    # Zero vectors do not have a defined cosine similarity.
    if float(np.linalg.norm(vector)) == 0.0:
        return None

    return vector


def load_annual_pool(
    files: Iterable[Path],
) -> np.ndarray:
    """
    Load and L2-normalise all valid embeddings for one year.

    Loading each annual pool once is faster than rereading the files
    for every repetition.
    """

    vectors: list[np.ndarray] = []
    expected_dimension: Optional[int] = None

    for file_path in files:
        with file_path.open(
            "r",
            encoding="utf-8",
            errors="ignore",
        ) as file:
            for line in file:
                vector = parse_vector(
                    line,
                    expected_dimension=expected_dimension,
                )

                if vector is None:
                    continue

                if expected_dimension is None:
                    expected_dimension = int(vector.size)

                vectors.append(vector)

    if not vectors:
        return np.zeros(
            (0, 0),
            dtype=np.float32,
        )

    pool = np.vstack(vectors).astype(
        np.float32,
        copy=False,
    )

    norms = np.linalg.norm(
        pool,
        axis=1,
        keepdims=True,
    )

    return (pool / norms).astype(
        np.float32,
        copy=False,
    )


def draw_breadth_scores(
    normalised_pool: np.ndarray,
    sample_size: int,
    n_draws: int,
    rng: np.random.Generator,
    batch_size: int = 100,
) -> np.ndarray:
    """
    Draw independent samples without replacement and calculate Breadth.

    The complete annual pool is restored before every draw.

    For unit-normalised vectors x_i, mean pairwise cosine similarity is:

        (||sum_i x_i||^2 - n) / (n * (n - 1))

    Breadth is mean pairwise cosine dissimilarity:

        (1 - mean_similarity) / 2
    """

    n_total = int(
        normalised_pool.shape[0]
    )

    if n_total < sample_size:
        raise ValueError(
            f"Pool contains {n_total} embeddings, "
            f"but {sample_size} are required."
        )

    if n_draws < 1:
        return np.empty(
            0,
            dtype=np.float64,
        )

    scores = np.empty(
        n_draws,
        dtype=np.float64,
    )

    denominator = float(
        sample_size * (sample_size - 1)
    )

    for start in range(
        0,
        n_draws,
        batch_size,
    ):
        stop = min(
            start + batch_size,
            n_draws,
        )

        current_batch = stop - start

        # Assign random ranks to every row. The sample_size lowest
        # ranks form a uniform sample without replacement.
        random_ranks = rng.random(
            (current_batch, n_total)
        )

        indices = np.argpartition(
            random_ranks,
            kth=sample_size - 1,
            axis=1,
        )[:, :sample_size]

        sampled_sums = normalised_pool[
            indices
        ].sum(
            axis=1,
            dtype=np.float64,
        )

        squared_norms = np.einsum(
            "ij,ij->i",
            sampled_sums,
            sampled_sums,
        )

        mean_similarities = (
            squared_norms - float(sample_size)
        ) / denominator

        mean_similarities = np.clip(
            mean_similarities,
            -1.0,
            1.0,
        )

        scores[start:stop] = (
            1.0 - mean_similarities
        ) / 2.0

    return scores


def annual_seed(
    base_seed: int,
    term: str,
    year: int,
) -> int:
    """Create a deterministic seed for each term-year."""

    group_code = zlib.crc32(
        f"{term}:{year}".encode("utf-8")
    )

    return int(
        (base_seed + group_code) % (2**32)
    )


def summarise_year(
    term: str,
    year: int,
    files: list[Path],
    sample_size: int,
    repetitions: int,
    ci_level: float,
    seed: int,
    batch_size: int,
) -> Optional[dict[str, object]]:
    """
    Calculate the annual mean Breadth score and its t-based interval.
    """

    pool = load_annual_pool(files)
    n_total = int(pool.shape[0])

    if n_total < sample_size:
        print(
            f"Skipping {term} {year}: "
            f"only {n_total} valid embeddings; "
            f"{sample_size} are required."
        )
        return None

    group_seed = annual_seed(
        seed,
        term,
        year,
    )

    rng = np.random.default_rng(
        group_seed
    )

    # R independent samples of N sentences.
    # The full annual pool is restored before each repetition.
    repetition_scores = draw_breadth_scores(
        normalised_pool=pool,
        sample_size=sample_size,
        n_draws=repetitions,
        rng=rng,
        batch_size=batch_size,
    )

    # Annual Breadth estimate: mean of the R repetitions.
    breadth_score = float(
        np.mean(repetition_scores)
    )

    if repetition_scores.size >= 2:
        # Sample SD across the R Breadth estimates.
        breadth_rep_sd = float(
            np.std(
                repetition_scores,
                ddof=1,
            )
        )

        # Standard error of the mean Breadth estimate.
        breadth_rep_se = float(
            breadth_rep_sd
            / math.sqrt(repetition_scores.size)
        )

        degrees_freedom = int(
            repetition_scores.size - 1
        )

        # For n_reps = 10 and ci = 0.95, this is approximately 2.262.
        t_critical = float(
            t.ppf(
                (1.0 + ci_level) / 2.0,
                df=degrees_freedom,
            )
        )

        breadth_ci_lo = float(
            breadth_score
            - t_critical * breadth_rep_se
        )

        breadth_ci_hi = float(
            breadth_score
            + t_critical * breadth_rep_se
        )

    else:
        breadth_rep_sd = float("nan")
        breadth_rep_se = float("nan")
        degrees_freedom = 0
        t_critical = float("nan")
        breadth_ci_lo = float("nan")
        breadth_ci_hi = float("nan")

    return {
        "term": term,
        "year": year,
        "year_start": year,
        "year_end": year,
        "n_total": n_total,
        "n_used_per_draw": sample_size,
        "n_reps": repetitions,

        # Mean of the R frequency-balanced Breadth estimates.
        "breadth_score": breadth_score,

        # Variation across those same R estimates.
        "breadth_rep_sd": breadth_rep_sd,
        "breadth_rep_se": breadth_rep_se,

        # t-based uncertainty interval around their mean.
        "ci_level": ci_level,
        "degrees_freedom": degrees_freedom,
        "t_critical": t_critical,
        "breadth_ci_lo": breadth_ci_lo,
        "breadth_ci_hi": breadth_ci_hi,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate frequency-balanced annual Breadth scores "
            "and t-based uncertainty intervals."
        )
    )

    parser.add_argument(
        "--dir",
        type=Path,
        required=True,
        help=(
            "Directory containing the *_XLL.txt embedding files."
        ),
    )

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Output CSV path.",
    )

    parser.add_argument(
        "--term_name",
        type=str,
        default=None,
        help=(
            "Term label written to the CSV. "
            "Defaults to the input directory name."
        ),
    )

    parser.add_argument(
        "--start_year",
        type=int,
        default=None,
        help=(
            "Only include years greater than or equal to this value."
        ),
    )

    parser.add_argument(
        "--end_year",
        type=int,
        default=None,
        help=(
            "Only include years less than or equal to this value."
        ),
    )

    parser.add_argument(
        "--n_per_year",
        type=int,
        default=50,
        help=(
            "Number of sentences sampled without replacement "
            "in each repetition."
        ),
    )

    parser.add_argument(
        "--n_reps",
        type=int,
        default=10,
        help=(
            "Number of independent frequency-balanced repetitions "
            "averaged to produce each annual score."
        ),
    )

    parser.add_argument(
        "--ci",
        type=float,
        default=0.95,
        help=(
            "Confidence level for the t-based interval. "
            "For example, 0.95 gives a 95%% interval."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help=(
            "Number of repetitions processed together. "
            "The default is sufficient for n_reps=10."
        ),
    )

    args = parser.parse_args()

    if not args.dir.exists():
        parser.error(
            f"Input directory does not exist: {args.dir}"
        )

    if args.n_per_year < 2:
        parser.error(
            "--n_per_year must be at least 2."
        )

    if args.n_reps < 2:
        parser.error(
            "--n_reps must be at least 2 "
            "to calculate a standard error and t interval."
        )

    if not 0.0 < args.ci < 1.0:
        parser.error(
            "--ci must be between 0 and 1."
        )

    if args.batch_size < 1:
        parser.error(
            "--batch_size must be at least 1."
        )

    term = (
        args.term_name.lower()
        if args.term_name
        else args.dir.name.lower()
    )

    groups = find_files_by_year(
        root=args.dir,
        start_year=args.start_year,
        end_year=args.end_year,
    )

    if not groups:
        print(
            "No matching *_XLL.txt files were found."
        )
        return

    rows: list[dict[str, object]] = []

    for year, files in sorted(groups.items()):
        result = summarise_year(
            term=term,
            year=year,
            files=files,
            sample_size=args.n_per_year,
            repetitions=args.n_reps,
            ci_level=args.ci,
            seed=args.seed,
            batch_size=args.batch_size,
        )

        if result is not None:
            rows.append(result)

    if not rows:
        print(
            "No annual Breadth scores were produced. "
            "All years may contain fewer than the required "
            "number of valid embeddings."
        )
        return

    dataframe = (
        pd.DataFrame(rows)
        .sort_values(
            ["term", "year"]
        )
        .reset_index(drop=True)
    )

    args.csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        args.csv,
        index=False,
        float_format="%.8f",
    )

    print(
        f"Wrote {len(dataframe)} rows -> {args.csv}"
    )


if __name__ == "__main__":
    main()