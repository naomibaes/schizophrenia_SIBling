#!/usr/bin/env python3
"""Compare Warriner- and NRC-VAD-based Sentiment/Intensity time series.

This script is deliberately separate from the primary Warriner pipeline. It:

1. loads the eight annual index files (2 targets x 2 dimensions x 2 lexicons);
2. restricts and validates the analysis period (default: 1985--2025);
3. compares normalized Warriner and NRC-VAD indices;
4. summarizes NRC-VAD coverage;
5. fits inverse-variance-weighted AR(1) Gaussian models by maximum likelihood;
6. optionally refits the primary model specifications with media attention; and
7. writes CSV results plus one appendix-ready 2 x 2 trajectory figure.

Run from the repository root, for example:

    python 1_nrc_vad_robustness.py \
        --data-dir output/SIB_trends \
        --output-dir output/nrc_robustness

For this project, media attention is stored in two target-specific files:

    python 1_nrc_vad_robustness.py \
        --data-dir output/SIB_trends \
        --output-dir output/nrc_robustness \
        --media-dir output/indices_complementary \
        --media-value-col proportion \
        --log-media

The expected filenames are
``rel_freq_text_counts_byyear_schizophrenia.csv`` and
``rel_freq_text_counts_byyear_schizophrenic.csv``. A single long-format file
remains supported through ``--media-file`` if needed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats


TARGETS = ("schizophrenia", "schizophrenic")
DIMENSIONS = ("valence", "arousal")
LEXICONS = ("warriner", "nrc")

# These are the specifications retained in the primary paper. The NRC-VAD
# robustness analysis fits these specifications irrespective of whether its own
# exploratory linear-versus-quadratic comparison selects the same model.
PRIMARY_SPECIFICATION = {
    ("schizophrenia", "valence"): "quadratic",
    ("schizophrenic", "valence"): "linear",
    ("schizophrenia", "arousal"): "quadratic",
    ("schizophrenic", "arousal"): "quadratic",
}


@dataclass
class AR1Fit:
    model_name: str
    term_names: list[str]
    estimates: np.ndarray
    standard_errors: np.ndarray
    t_values: np.ndarray
    p_values: np.ndarray
    rho: float
    sigma2_ml: float
    log_likelihood: float
    aic: float
    n: int
    residual_df: int
    converged: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NRC-VAD robustness analyses against Warriner indices."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("output/SIB_trends"),
        help="Directory containing the eight annual index CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/nrc_robustness"),
        help="New directory for robustness outputs.",
    )
    parser.add_argument("--year-min", type=int, default=1985)
    parser.add_argument("--year-max", type=int, default=2025)

    media_source = parser.add_mutually_exclusive_group()
    media_source.add_argument(
        "--media-file",
        type=Path,
        default=None,
        help="Optional long-format media-attention CSV.",
    )
    media_source.add_argument(
        "--media-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing one target-specific media-attention CSV "
            "per target."
        ),
    )

    parser.add_argument(
        "--media-file-pattern",
        default="rel_freq_text_counts_byyear_{target}.csv",
        help=(
            "Filename pattern within --media-dir; it must contain the "
            "placeholder '{target}'."
        ),
    )
    parser.add_argument("--media-target-col", default="target")
    parser.add_argument("--media-year-col", default="year")
    parser.add_argument(
        "--media-value-col",
        default="proportion",
        help="Column containing article-relative frequency or its log.",
    )
    parser.add_argument(
        "--log-media",
        action="store_true",
        help="Natural-log transform the media value before model fitting.",
    )
    parser.add_argument(
        "--figure-format",
        choices=("png", "pdf"),
        default="png",
    )
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help=(
            "Run every statistical analysis without importing Matplotlib or "
            "creating the trajectory figure."
        ),
    )

    return parser.parse_args()


def expected_file(
    data_dir: Path,
    target: str,
    dimension: str,
    lexicon: str,
) -> Path:
    suffix = "_nrc" if lexicon == "nrc" else ""
    return data_dir / f"{target}_annual_{dimension}_indices{suffix}.csv"


def required_index_columns(dimension: str) -> tuple[str, str]:
    return (
        f"normalized_{dimension}_index",
        f"normalized_se_{dimension}_index",
    )


def validate_years(
    df: pd.DataFrame,
    source: Path,
    year_min: int,
    year_max: int,
) -> pd.DataFrame:
    if "year" not in df.columns:
        raise ValueError(f"{source}: missing required column 'year'.")

    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")

    if out["year"].isna().any():
        raise ValueError(f"{source}: one or more year values are not numeric.")

    out["year"] = out["year"].astype(int)
    out = out.loc[out["year"].between(year_min, year_max)].copy()

    duplicated = out.loc[
        out["year"].duplicated(keep=False),
        "year",
    ].tolist()

    if duplicated:
        raise ValueError(
            f"{source}: duplicate analysis years: "
            f"{sorted(set(duplicated))}"
        )

    expected = set(range(year_min, year_max + 1))
    observed = set(out["year"])
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)

    if missing or extra:
        raise ValueError(
            f"{source}: invalid year coverage; "
            f"missing={missing}, extra={extra}."
        )

    return out.sort_values("year").reset_index(drop=True)


def load_index_series(
    source: Path,
    target: str,
    dimension: str,
    lexicon: str,
    year_min: int,
    year_max: int,
) -> pd.DataFrame:
    if not source.exists():
        raise FileNotFoundError(
            f"Required input not found: {source}\n"
            "Make sure both NRC-VAD arousal files have also been copied into "
            "the SIB_trends directory."
        )

    df = pd.read_csv(source)
    df = validate_years(
        df,
        source,
        year_min,
        year_max,
    )

    index_col, se_col = required_index_columns(dimension)
    missing = [
        column
        for column in (index_col, se_col)
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{source}: missing required columns {missing}."
        )

    if "target" in df.columns:
        file_targets = set(
            df["target"]
            .dropna()
            .astype(str)
            .str.casefold()
        )

        if file_targets and file_targets != {target}:
            raise ValueError(
                f"{source}: target column contains "
                f"{sorted(file_targets)}, expected only '{target}'."
            )

    for column in (index_col, se_col):
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if df[column].isna().any():
            raise ValueError(
                f"{source}: missing or nonnumeric values "
                f"in '{column}'."
            )

    if not df[index_col].between(0, 1).all():
        raise ValueError(
            f"{source}: '{index_col}' must be on the "
            "normalized 0--1 scale."
        )

    if (df[se_col] <= 0).any():
        raise ValueError(
            f"{source}: '{se_col}' must contain positive values."
        )

    out = pd.DataFrame(
        {
            "target": target,
            "dimension": dimension,
            "lexicon": lexicon,
            "year": df["year"],
            "normalized_index": df[index_col],
            "normalized_se": df[se_col],
        }
    )

    # NRC outputs also contain coverage information; retain it when present.
    if lexicon == "nrc":
        coverage_columns = {
            "eligible_context_tokens": "eligible_context_tokens",
            f"nrc_{dimension}_covered_tokens": "covered_tokens",
            f"nrc_{dimension}_coverage_proportion": "coverage_proportion",
        }

        missing_coverage = [
            column
            for column in coverage_columns
            if column not in df.columns
        ]

        if missing_coverage:
            raise ValueError(
                f"{source}: NRC file is missing coverage columns "
                f"{missing_coverage}."
            )

        for source_col, output_col in coverage_columns.items():
            values = pd.to_numeric(
                df[source_col],
                errors="coerce",
            )

            if values.isna().any():
                raise ValueError(
                    f"{source}: nonnumeric values in '{source_col}'."
                )

            out[output_col] = values

    return out


def load_all_indices(
    data_dir: Path,
    year_min: int,
    year_max: int,
) -> pd.DataFrame:
    frames = []
    missing_files = []

    for target in TARGETS:
        for dimension in DIMENSIONS:
            for lexicon in LEXICONS:
                source = expected_file(
                    data_dir,
                    target,
                    dimension,
                    lexicon,
                )

                if not source.exists():
                    missing_files.append(source)
                    continue

                frames.append(
                    load_index_series(
                        source,
                        target,
                        dimension,
                        lexicon,
                        year_min,
                        year_max,
                    )
                )

    if missing_files:
        formatted = "\n".join(
            f"  - {path}"
            for path in missing_files
        )
        raise FileNotFoundError(
            f"Missing required annual index files:\n{formatted}"
        )

    return pd.concat(frames, ignore_index=True)


def make_comparison_wide(
    indices: pd.DataFrame,
) -> pd.DataFrame:
    wide = indices.pivot(
        index=["target", "dimension", "year"],
        columns="lexicon",
        values=["normalized_index", "normalized_se"],
    )

    wide.columns = [
        f"{metric}_{lexicon}"
        for metric, lexicon in wide.columns
    ]
    wide = wide.reset_index()

    required = [
        "normalized_index_warriner",
        "normalized_index_nrc",
        "normalized_se_warriner",
        "normalized_se_nrc",
    ]

    if wide[required].isna().any().any():
        raise ValueError(
            "The Warriner/NRC merge produced missing annual values."
        )

    return (
        wide
        .sort_values(["target", "dimension", "year"])
        .reset_index(drop=True)
    )


def agreement_statistics(
    wide: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (target, dimension), group in wide.groupby(
        ["target", "dimension"]
    ):
        group = group.sort_values("year")

        warriner = group[
            "normalized_index_warriner"
        ].to_numpy()

        nrc = group[
            "normalized_index_nrc"
        ].to_numpy()

        pearson_r, pearson_p = stats.pearsonr(
            warriner,
            nrc,
        )

        spearman_rho, spearman_p = stats.spearmanr(
            warriner,
            nrc,
        )

        diff_r, diff_p = stats.pearsonr(
            np.diff(warriner),
            np.diff(nrc),
        )

        difference = nrc - warriner

        rows.append(
            {
                "target": target,
                "dimension": dimension,
                "n_years": len(group),
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_rho": spearman_rho,
                "spearman_p": spearman_p,
                "first_difference_pearson_r": diff_r,
                "first_difference_pearson_p": diff_p,
                "mean_signed_difference_nrc_minus_warriner": (
                    difference.mean()
                ),
                "mean_absolute_difference": (
                    np.abs(difference).mean()
                ),
                "rmse": math.sqrt(
                    np.mean(difference**2)
                ),
            }
        )

    return pd.DataFrame(rows)


def nrc_coverage_summary(
    indices: pd.DataFrame,
) -> pd.DataFrame:
    nrc = indices.loc[
        indices["lexicon"] == "nrc"
    ].copy()

    rows = []

    for (target, dimension), group in nrc.groupby(
        ["target", "dimension"]
    ):
        eligible = int(
            group["eligible_context_tokens"].sum()
        )
        matched = int(
            group["covered_tokens"].sum()
        )
        yearly = group["coverage_proportion"]

        rows.append(
            {
                "target": target,
                "dimension": dimension,
                "n_years": len(group),
                "eligible_context_tokens": eligible,
                "matched_context_tokens": matched,
                "global_coverage": matched / eligible,
                "yearly_mean_coverage": yearly.mean(),
                "yearly_sd_coverage": yearly.std(ddof=1),
                "yearly_min_coverage": yearly.min(),
                "yearly_max_coverage": yearly.max(),
            }
        )

    return pd.DataFrame(rows)


def ar1_correlation(
    n: int,
    rho: float,
) -> np.ndarray:
    locations = np.arange(n)
    return rho ** np.abs(
        np.subtract.outer(locations, locations)
    )


def design_matrix(
    data: pd.DataFrame,
    specification: str,
    media_column: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    year_c = (
        data["year"].to_numpy(dtype=float)
        - data["year"].min()
    )

    columns = [
        np.ones(len(data)),
        year_c,
    ]
    names = [
        "Intercept",
        "year_c",
    ]

    if specification == "quadratic":
        columns.append(year_c**2)
        names.append("year_c_squared")

    elif specification != "linear":
        raise ValueError(
            f"Unknown specification: {specification}"
        )

    if media_column is not None:
        media = data[
            media_column
        ].to_numpy(dtype=float)

        media = media - media.mean()
        columns.append(media)
        names.append("media_attention_centered")

    return np.column_stack(columns), names


def fit_weighted_ar1_ml(
    data: pd.DataFrame,
    specification: str,
    model_name: str,
    media_column: str | None = None,
) -> AR1Fit:
    """Fit Gaussian GLS with covariance sigma^2 D R(rho) D by profile ML.

    D is diagonal with the annual normalized standard errors and R is the AR(1)
    correlation matrix. This implements inverse-variance weighting together
    with serially correlated annual residuals.
    """

    data = (
        data
        .sort_values("year")
        .reset_index(drop=True)
    )

    y = data[
        "normalized_index"
    ].to_numpy(dtype=float)

    annual_se = data[
        "normalized_se"
    ].to_numpy(dtype=float)

    if (
        np.any(~np.isfinite(y))
        or np.any(~np.isfinite(annual_se))
    ):
        raise ValueError(
            f"{model_name}: outcome or SE contains nonfinite values."
        )

    if np.any(annual_se <= 0):
        raise ValueError(
            f"{model_name}: all annual SEs must be positive."
        )

    X, term_names = design_matrix(
        data,
        specification,
        media_column,
    )

    n, p = X.shape

    def profile_at_rho(
        rho: float,
        full: bool = False,
    ):
        R = ar1_correlation(n, rho)

        covariance_base = (
            np.multiply.outer(
                annual_se,
                annual_se,
            )
            * R
        )

        try:
            chol = linalg.cho_factor(
                covariance_base,
                lower=True,
                check_finite=False,
            )

            vinv_x = linalg.cho_solve(
                chol,
                X,
                check_finite=False,
            )

            vinv_y = linalg.cho_solve(
                chol,
                y,
                check_finite=False,
            )

            xt_vinv_x = X.T @ vinv_x

            beta = linalg.solve(
                xt_vinv_x,
                X.T @ vinv_y,
                assume_a="sym",
            )

            residual = y - X @ beta

            vinv_residual = linalg.cho_solve(
                chol,
                residual,
                check_finite=False,
            )

            q = float(
                residual.T @ vinv_residual
            )

            sigma2_ml = max(
                q / n,
                np.finfo(float).tiny,
            )

            logdet_base = (
                2.0
                * np.log(
                    np.diag(chol[0])
                ).sum()
            )

            log_likelihood = -0.5 * (
                n
                * (
                    math.log(2.0 * math.pi)
                    + 1.0
                    + math.log(sigma2_ml)
                )
                + logdet_base
            )

        except (
            linalg.LinAlgError,
            ValueError,
            FloatingPointError,
        ):
            return None if full else np.inf

        if not full:
            return -log_likelihood

        return (
            beta,
            xt_vinv_x,
            sigma2_ml,
            log_likelihood,
        )

    optimization = optimize.minimize_scalar(
        profile_at_rho,
        bounds=(-0.98, 0.98),
        method="bounded",
        options={
            "xatol": 1e-10,
            "maxiter": 1000,
        },
    )

    rho = float(optimization.x)
    fitted = profile_at_rho(
        rho,
        full=True,
    )

    if fitted is None:
        raise RuntimeError(
            f"{model_name}: AR(1) model fitting failed."
        )

    (
        beta,
        xt_vinv_x,
        sigma2_ml,
        log_likelihood,
    ) = fitted

    beta_covariance = (
        sigma2_ml
        * linalg.inv(xt_vinv_x)
    )

    standard_errors = np.sqrt(
        np.diag(beta_covariance)
    )

    t_values = beta / standard_errors
    residual_df = n - p

    p_values = 2.0 * stats.t.sf(
        np.abs(t_values),
        df=residual_df,
    )

    # Count regression coefficients, rho, and residual scale in AIC.
    parameter_count = p + 2
    aic = (
        -2.0 * log_likelihood
        + 2.0 * parameter_count
    )

    return AR1Fit(
        model_name=model_name,
        term_names=term_names,
        estimates=beta,
        standard_errors=standard_errors,
        t_values=t_values,
        p_values=p_values,
        rho=rho,
        sigma2_ml=sigma2_ml,
        log_likelihood=log_likelihood,
        aic=aic,
        n=n,
        residual_df=residual_df,
        converged=bool(optimization.success),
    )


def coefficient_rows(
    fit: AR1Fit,
    target: str,
    dimension: str,
    specification: str,
    includes_media: bool,
) -> list[dict]:
    rows = []

    for (
        term,
        estimate,
        se,
        t_value,
        p_value,
    ) in zip(
        fit.term_names,
        fit.estimates,
        fit.standard_errors,
        fit.t_values,
        fit.p_values,
    ):
        rows.append(
            {
                "target": target,
                "dimension": dimension,
                "lexicon": "nrc",
                "model": fit.model_name,
                "specification": specification,
                "includes_media_attention": includes_media,
                "term": term,
                "estimate": estimate,
                "standard_error": se,
                "t_value": t_value,
                "p_value": p_value,
                "rho": fit.rho,
                "log_likelihood": fit.log_likelihood,
                "aic": fit.aic,
                "n": fit.n,
                "residual_df": fit.residual_df,
                "converged": fit.converged,
            }
        )

    return rows


def load_media_attention(
    args: argparse.Namespace,
) -> pd.DataFrame | None:
    if (
        args.media_file is None
        and args.media_dir is None
    ):
        return None

    if args.media_dir is not None:
        if not args.media_dir.is_dir():
            raise FileNotFoundError(
                "Media-attention directory not found: "
                f"{args.media_dir}"
            )

        if "{target}" not in args.media_file_pattern:
            raise ValueError(
                "--media-file-pattern must contain '{target}'."
            )

        frames = []

        for target in TARGETS:
            source = (
                args.media_dir
                / args.media_file_pattern.format(
                    target=target
                )
            )

            if not source.exists():
                raise FileNotFoundError(
                    "Target-specific media-attention file "
                    f"not found: {source}"
                )

            target_media = pd.read_csv(source)

            required = {
                args.media_year_col,
                args.media_value_col,
            }

            missing = sorted(
                required
                - set(target_media.columns)
            )

            if missing:
                raise ValueError(
                    f"{source}: missing columns {missing}."
                )

            target_media = target_media.rename(
                columns={
                    args.media_year_col: "year",
                    args.media_value_col: "media_attention",
                }
            )[
                ["year", "media_attention"]
            ]

            target_media.insert(
                0,
                "target",
                target,
            )

            frames.append(target_media)

        media = pd.concat(
            frames,
            ignore_index=True,
        )

    else:
        if not args.media_file.exists():
            raise FileNotFoundError(
                "Media-attention file not found: "
                f"{args.media_file}"
            )

        media = pd.read_csv(
            args.media_file
        )

        required = {
            args.media_target_col,
            args.media_year_col,
            args.media_value_col,
        }

        missing = sorted(
            required
            - set(media.columns)
        )

        if missing:
            raise ValueError(
                "Media-attention file is missing "
                f"columns {missing}."
            )

        media = media.rename(
            columns={
                args.media_target_col: "target",
                args.media_year_col: "year",
                args.media_value_col: "media_attention",
            }
        )[
            ["target", "year", "media_attention"]
        ]

    media["target"] = (
        media["target"]
        .astype(str)
        .str.casefold()
        .str.strip()
    )

    media["year"] = pd.to_numeric(
        media["year"],
        errors="coerce",
    )

    media["media_attention"] = pd.to_numeric(
        media["media_attention"],
        errors="coerce",
    )

    media = media.loc[
        media["target"].isin(TARGETS)
        & media["year"].between(
            args.year_min,
            args.year_max,
        )
    ].copy()

    if media.isna().any().any():
        raise ValueError(
            "Media-attention keys or values contain missing data."
        )

    media["year"] = media[
        "year"
    ].astype(int)

    if media.duplicated(
        ["target", "year"]
    ).any():
        raise ValueError(
            "Media-attention file has duplicate target-year rows."
        )

    if args.log_media:
        if (
            media["media_attention"] <= 0
        ).any():
            raise ValueError(
                "Cannot log-transform nonpositive "
                "media-attention values."
            )

        media["media_attention"] = np.log(
            media["media_attention"]
        )

    for target in TARGETS:
        target_media = media.loc[
            media["target"] == target
        ]

        expected = set(
            range(
                args.year_min,
                args.year_max + 1,
            )
        )

        missing_years = sorted(
            expected
            - set(target_media["year"])
        )

        if missing_years:
            raise ValueError(
                f"Media-attention data for {target} "
                f"are missing years {missing_years}."
            )

    return media


def run_nrc_models(
    indices: pd.DataFrame,
    media: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nrc = indices.loc[
        indices["lexicon"] == "nrc"
    ].copy()

    comparisons = []
    coefficients = []

    for (target, dimension), data in nrc.groupby(
        ["target", "dimension"]
    ):
        data = (
            data
            .sort_values("year")
            .copy()
        )

        linear = fit_weighted_ar1_ml(
            data,
            "linear",
            model_name="unadjusted_linear",
        )

        quadratic = fit_weighted_ar1_ml(
            data,
            "quadratic",
            model_name="unadjusted_quadratic",
        )

        coefficients.extend(
            coefficient_rows(
                linear,
                target,
                dimension,
                "linear",
                False,
            )
        )

        coefficients.extend(
            coefficient_rows(
                quadratic,
                target,
                dimension,
                "quadratic",
                False,
            )
        )

        lr_statistic = max(
            0.0,
            2.0
            * (
                quadratic.log_likelihood
                - linear.log_likelihood
            ),
        )

        lr_p = stats.chi2.sf(
            lr_statistic,
            df=1,
        )

        delta_aic = (
            quadratic.aic
            - linear.aic
        )

        comparisons.append(
            {
                "target": target,
                "dimension": dimension,
                "linear_log_likelihood": linear.log_likelihood,
                "quadratic_log_likelihood": (
                    quadratic.log_likelihood
                ),
                "linear_aic": linear.aic,
                "quadratic_aic": quadratic.aic,
                "quadratic_minus_linear_aic": delta_aic,
                "likelihood_ratio": lr_statistic,
                "likelihood_ratio_df": 1,
                "likelihood_ratio_p": lr_p,
                "nrc_comparison_supports_quadratic": bool(
                    lr_p < 0.05
                    and delta_aic < 0
                ),
                "primary_paper_specification": (
                    PRIMARY_SPECIFICATION[
                        (target, dimension)
                    ]
                ),
            }
        )

        if media is not None:
            adjusted = data.merge(
                media,
                on=["target", "year"],
                how="left",
                validate="one_to_one",
            )

            if adjusted[
                "media_attention"
            ].isna().any():
                raise ValueError(
                    "Media-attention merge failed for "
                    f"{target} {dimension}."
                )

            specification = PRIMARY_SPECIFICATION[
                (target, dimension)
            ]

            adjusted_fit = fit_weighted_ar1_ml(
                adjusted,
                specification,
                model_name=(
                    "primary_specification_with_media_attention"
                ),
                media_column="media_attention",
            )

            coefficients.extend(
                coefficient_rows(
                    adjusted_fit,
                    target,
                    dimension,
                    specification,
                    True,
                )
            )

    return (
        pd.DataFrame(comparisons),
        pd.DataFrame(coefficients),
    )


def make_overlay_figure(
    indices: pd.DataFrame,
    output_file: Path,
    year_min: int,
    year_max: int,
) -> None:
    # Import Matplotlib only when a plot is requested so --skip-plot remains
    # usable in environments where Matplotlib is unavailable.
    import matplotlib.pyplot as plt

    labels = {
        "valence": "Sentiment (valence)",
        "arousal": "Intensity (arousal)",
    }

    colors = {
        "warriner": "#1f77b4",
        "nrc": "#d95f02",
    }

    line_styles = {
        "warriner": "-",
        "nrc": "--",
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.5, 6.8),
        sharex=True,
        sharey=True,
    )

    for row, target in enumerate(TARGETS):
        for col, dimension in enumerate(DIMENSIONS):
            ax = axes[row, col]

            panel = indices.loc[
                (indices["target"] == target)
                & (indices["dimension"] == dimension)
            ]

            for lexicon in LEXICONS:
                series = (
                    panel.loc[
                        panel["lexicon"] == lexicon
                    ]
                    .sort_values("year")
                    .copy()
                )

                values = series[
                    "normalized_index"
                ].astype(float)

                standard_deviation = values.std(
                    ddof=1
                )

                if (
                    not np.isfinite(
                        standard_deviation
                    )
                    or standard_deviation == 0
                ):
                    raise ValueError(
                        "Cannot standardize "
                        f"{target}, {dimension}, {lexicon}."
                    )

                standardized_values = (
                    values - values.mean()
                ) / standard_deviation

                display_name = (
                    "Warriner"
                    if lexicon == "warriner"
                    else "NRC-VAD"
                )

                ax.plot(
                    series["year"],
                    standardized_values,
                    color=colors[lexicon],
                    linestyle=line_styles[lexicon],
                    linewidth=2.0,
                    label=display_name,
                )

            ax.axhline(
                0,
                color="gray",
                linewidth=0.8,
                linestyle=":",
                alpha=0.7,
            )

            ax.set_title(
                f"{target.capitalize()}: "
                f"{labels[dimension]}",
                fontsize=10,
            )

            ax.grid(
                axis="y",
                alpha=0.22,
                linewidth=0.7,
            )

            ax.set_xlim(
                year_min,
                year_max,
            )

            ax.tick_params(
                labelsize=8.5
            )

            if col == 0:
                ax.set_ylabel(
                    "Within-series standardized index ($z$)",
                    fontsize=9,
                )

            if row == 1:
                ax.set_xlabel(
                    "Year",
                    fontsize=9,
                )

    handles, legend_labels = (
        axes[0, 0]
        .get_legend_handles_labels()
    )

    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def write_readme(
    output_dir: Path,
    args: argparse.Namespace,
    agreement: pd.DataFrame,
    comparisons: pd.DataFrame,
    media_used: bool,
) -> None:
    lines: list[str] = [
        "NRC-VAD robustness analysis",
        "===========================",
        f"Years: {args.year_min}-{args.year_max}",
        "Outcomes compared on their normalized 0-1 scales.",
        "",
        "Annual lexicon agreement (Pearson r)",
        "------------------------------------",
    ]

    for row in agreement.itertuples(
        index=False
    ):
        lines.append(
            f"{row.target}, {row.dimension}: "
            f"r={row.pearson_r:.4f}, "
            f"p={row.pearson_p:.4g}"
        )

    lines.extend(
        [
            "",
            "NRC linear-versus-quadratic comparisons",
            "-----------------------------------------",
        ]
    )

    for row in comparisons.itertuples(
        index=False
    ):
        selected = (
            "quadratic"
            if row.nrc_comparison_supports_quadratic
            else "linear"
        )

        lines.append(
            f"{row.target}, {row.dimension}: "
            f"LR={row.likelihood_ratio:.4f}, "
            f"p={row.likelihood_ratio_p:.4g}, "
            "delta AIC="
            f"{row.quadratic_minus_linear_aic:.3f}; "
            f"comparison favors {selected}; "
            "primary paper specification="
            f"{row.primary_paper_specification}."
        )

    lines.extend(
        [
            "",
            "Media-attention-adjusted primary specifications: "
            + (
                "fitted"
                if media_used
                else "not fitted"
            ),
        ]
    )

    if not media_used:
        lines.append(
            "Supply --media-dir (or --media-file) "
            "to fit the adjusted models."
        )

    lines.extend(
        [
            "",
            "Important interpretation note",
            "-----------------------------",
            (
                "The principal robustness question is whether direction, "
                "shape, and inferential"
            ),
            (
                "conclusions are consistent across lexicons. Raw Warriner "
                "and NRC-VAD scores"
            ),
            (
                "are on different scales and should not be compared "
                "directly."
            ),
        ]
    )

    (
        output_dir
        / "README_results.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    indices = load_all_indices(
        args.data_dir,
        args.year_min,
        args.year_max,
    )

    comparison_wide = make_comparison_wide(
        indices
    )

    agreement = agreement_statistics(
        comparison_wide
    )

    coverage = nrc_coverage_summary(
        indices
    )

    media = load_media_attention(
        args
    )

    (
        model_comparisons,
        model_coefficients,
    ) = run_nrc_models(
        indices,
        media,
    )

    indices.to_csv(
        args.output_dir
        / "validated_annual_indices_long.csv",
        index=False,
    )

    comparison_wide.to_csv(
        args.output_dir
        / "annual_lexicon_comparison.csv",
        index=False,
    )

    agreement.to_csv(
        args.output_dir
        / "lexicon_agreement.csv",
        index=False,
    )

    coverage.to_csv(
        args.output_dir
        / "nrc_coverage_summary.csv",
        index=False,
    )

    model_comparisons.to_csv(
        args.output_dir
        / "nrc_linear_quadratic_comparisons.csv",
        index=False,
    )

    model_coefficients.to_csv(
        args.output_dir
        / "nrc_model_coefficients.csv",
        index=False,
    )

    figure_file = None
    plot_error = None

    if not args.skip_plot:
        candidate_figure = (
            args.output_dir
            / (
                "warriner_nrc_trajectory_overlay_z."
                f"{args.figure_format}"
            )
        )

        try:
            make_overlay_figure(
                indices,
                candidate_figure,
                args.year_min,
                args.year_max,
            )
            figure_file = candidate_figure

        except (
            ImportError,
            ModuleNotFoundError,
        ) as exc:
            plot_error = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                "WARNING: Statistical outputs were created, "
                "but the figure was skipped because "
                "Matplotlib could not be imported."
            )

    write_readme(
        args.output_dir,
        args,
        agreement,
        model_comparisons,
        media_used=media is not None,
    )

    run_manifest = {
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "year_min": args.year_min,
        "year_max": args.year_max,
        "media_file": (
            str(args.media_file)
            if args.media_file
            else None
        ),
        "media_dir": (
            str(args.media_dir)
            if args.media_dir
            else None
        ),
        "media_file_pattern": (
            args.media_file_pattern
            if args.media_dir is not None
            else None
        ),
        "media_value_col": (
            args.media_value_col
            if (
                args.media_file is not None
                or args.media_dir is not None
            )
            else None
        ),
        "media_log_transformed": bool(
            (
                args.media_file is not None
                or args.media_dir is not None
            )
            and args.log_media
        ),
        "plot_requested": not args.skip_plot,
        "plot_created": figure_file is not None,
        "plot_error": plot_error,
        "primary_specifications": {
            f"{target}_{dimension}": specification
            for (
                target,
                dimension,
            ), specification in PRIMARY_SPECIFICATION.items()
        },
    }

    (
        args.output_dir
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            run_manifest,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "Robustness analysis complete. "
        f"Outputs saved to: {args.output_dir}"
    )

    if figure_file is not None:
        print(
            "Appendix-ready comparison figure: "
            f"{figure_file}"
        )

    elif args.skip_plot:
        print(
            "Plotting was skipped as requested; "
            "all statistical outputs were created."
        )

    if media is None:
        print(
            "NOTE: media-attention-adjusted models were not fitted. "
            "Supply --media-dir (or --media-file) to add them."
        )


if __name__ == "__main__":
    main()