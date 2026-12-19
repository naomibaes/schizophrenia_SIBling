"""Run from the TDM project root after Publisher_coverage.py.
No model or GPU required.

Uses original ordered XL-LEXEME outputs, not the lexicon exclusions.

References:
output/SIB_trends/breadth_scores_{target}_yearly_n50_rep10_1985_2025.csv
in naomibaes/schizophrenia_SIBling.

Baseline reference is included for offline use.
"""

import io
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("output")
OUT = ROOT / "robustness_publisher"
EMB = ROOT / "embeddings/sentences_all"


# Original frequency-balanced Breadth estimates for validation.
REF = """target,year,n_total,breadth,breadth_se
schizophrenia,1985,372,0.18660225,0.00446842
schizophrenia,1986,487,0.19650208,0.00386204
schizophrenia,1987,690,0.20364005,0.00422881
schizophrenia,1988,788,0.20642232,0.00345833
schizophrenia,1989,835,0.20744166,0.00244765
schizophrenia,1990,895,0.20372858,0.00390031
schizophrenia,1991,852,0.20724652,0.00287829
schizophrenia,1992,981,0.20787470,0.00490129
schizophrenia,1993,918,0.20104472,0.00414425
schizophrenia,1994,1127,0.19767204,0.00528975
schizophrenia,1995,1023,0.19384846,0.00423432
schizophrenia,1996,1253,0.19629366,0.00210443
schizophrenia,1997,1470,0.19946988,0.00438624
schizophrenia,1998,2198,0.19483251,0.00400868
schizophrenia,1999,2540,0.20583132,0.00570997
schizophrenia,2000,2179,0.20177452,0.00299349
schizophrenia,2001,2635,0.21414943,0.00502640
schizophrenia,2002,3567,0.19712287,0.00495318
schizophrenia,2003,2902,0.20057797,0.00415454
schizophrenia,2004,2810,0.20563783,0.00530966
schizophrenia,2005,3104,0.20131649,0.00625489
schizophrenia,2006,3496,0.21100836,0.00494282
schizophrenia,2007,3810,0.21282598,0.00314504
schizophrenia,2008,3682,0.21314491,0.00486023
schizophrenia,2009,3333,0.21421165,0.00365740
schizophrenia,2010,3358,0.20728804,0.00473155
schizophrenia,2011,3853,0.20772456,0.00591907
schizophrenia,2012,3569,0.20850429,0.00468237
schizophrenia,2013,4114,0.21210591,0.00342335
schizophrenia,2014,4245,0.21157023,0.00282557
schizophrenia,2015,4325,0.21364233,0.00417631
schizophrenia,2016,4127,0.21672079,0.00488672
schizophrenia,2017,3483,0.22165481,0.00549823
schizophrenia,2018,2996,0.21124513,0.00465454
schizophrenia,2019,3390,0.19995291,0.00456917
schizophrenia,2020,2468,0.21579371,0.00374454
schizophrenia,2021,2582,0.22365594,0.00397775
schizophrenia,2022,2859,0.21427086,0.00470576
schizophrenia,2023,3014,0.20853288,0.00365337
schizophrenia,2024,2808,0.20996601,0.00342159
schizophrenia,2025,1820,0.21088228,0.00287556
schizophrenic,1985,439,0.19132787,0.00551116
schizophrenic,1986,491,0.18759266,0.00325194
schizophrenic,1987,663,0.19148543,0.00592474
schizophrenic,1988,678,0.19248808,0.00431674
schizophrenic,1989,739,0.19060090,0.00388946
schizophrenic,1990,779,0.18484558,0.00409615
schizophrenic,1991,787,0.18826922,0.00309325
schizophrenic,1992,698,0.18198633,0.00373176
schizophrenic,1993,739,0.19828710,0.00314654
schizophrenic,1994,888,0.18950789,0.00350646
schizophrenic,1995,785,0.19324381,0.00613848
schizophrenic,1996,899,0.19387983,0.00303949
schizophrenic,1997,959,0.18612878,0.00428190
schizophrenic,1998,1184,0.18209391,0.00282336
schizophrenic,1999,1321,0.19768276,0.00568641
schizophrenic,2000,1145,0.19144901,0.00357242
schizophrenic,2001,1239,0.18999532,0.00499752
schizophrenic,2002,1552,0.19463463,0.00620972
schizophrenic,2003,1375,0.19195371,0.00376909
schizophrenic,2004,1299,0.19054884,0.00341413
schizophrenic,2005,1080,0.19770832,0.00469419
schizophrenic,2006,1291,0.20383306,0.00466092
schizophrenic,2007,1270,0.19278586,0.00570061
schizophrenic,2008,1275,0.19200393,0.00327253
schizophrenic,2009,1174,0.20536694,0.00510199
schizophrenic,2010,1057,0.20088672,0.00355881
schizophrenic,2011,1257,0.19871208,0.00521035
schizophrenic,2012,1083,0.20069574,0.00336235
schizophrenic,2013,1011,0.20670508,0.00370562
schizophrenic,2014,1017,0.20318106,0.00309829
schizophrenic,2015,1100,0.18439875,0.00355377
schizophrenic,2016,766,0.20030505,0.00265359
schizophrenic,2017,838,0.19818841,0.00519394
schizophrenic,2018,591,0.19641013,0.00731963
schizophrenic,2019,443,0.18853832,0.00449684
schizophrenic,2020,388,0.20299402,0.00469039
schizophrenic,2021,299,0.19482984,0.00454622
schizophrenic,2022,319,0.19422700,0.00388714
schizophrenic,2023,280,0.19391770,0.00506748
schizophrenic,2024,240,0.21223266,0.00428795
schizophrenic,2025,159,0.20289294,0.00431277"""


def scores(vectors, term, year):
    """Calculate frequency-balanced annual Breadth and SE."""

    n = len(vectors)

    if n < 50:
        raise ValueError(
            f"{term} {year}: only {n} eligible vectors. "
            "Do not sample with replacement."
        )

    # Reproduce the original deterministic annual seed.
    rng = np.random.default_rng(
        zlib.crc32(f"{term}:{year}".encode())
    )

    # Ten independent samples of 50 embeddings.
    # Sampling without replacement within each draw.
    # Restore the complete pool between draws.
    idx = np.argpartition(
        rng.random((10, n)),
        49,
        axis=1
    )[:, :50]

    # Mean pairwise cosine similarity for unit-normalised vectors.
    sums = vectors[idx].sum(axis=1, dtype=np.float64)

    sim = (
        np.einsum("ij,ij->i", sums, sums) - 50
    ) / (50 * 49)

    # Rescale cosine distance to the theoretical 0–1 range.
    draws = (1 - np.clip(sim, -1, 1)) / 2

    return draws.mean(), draws.std(ddof=1) / np.sqrt(10)


def analyze(term, year, d, panel, ref):
    """Compute full-corpus and publisher-restricted Breadth."""

    label = f"{term} {year}"
    folder = EMB / term

    # The original embedding files use different naming
    # conventions for the two lexical forms.
    if term == "schizophrenia":
        stem = f"{term}_raw-sentence_US_Newsstream_{year}"
    else:
        stem = f"{term}_raw-sentences_us_Newsstream_{year}"

    raw = folder / (stem + ".txt")
    xll = folder / (stem + "_XLL.txt")

    if not xll.is_file():
        raise FileNotFoundError(
            f"Missing {xll}. Check the saved embedding directory."
        )

    # Rebuild the notebook's unique, shuffled input list.
    # Each sentence is eligible if ANY panel article used it.
    original = d.raw_sent.drop_duplicates().sample(
        frac=1,
        random_state=42
    )

    expected = [
        s.strip() for s in original if s.strip()
    ]

    if (
        any("\n" in s or "\r" in s for s in expected)
        or len(set(expected)) != len(expected)
    ):
        raise ValueError(
            f"{label}: ambiguous sentence boundaries "
            "or duplicates after stripping."
        )

    # Recover the original sentence order where available.
    if raw.is_file():

        with raw.open(encoding="utf-8") as fh:
            lines = [
                s.strip() for s in fh if s.strip()
            ]

        if (
            len(lines) != len(expected)
            or set(lines) != set(expected)
        ):
            raise ValueError(
                f"{label}: saved sentence set differs from "
                "cleaned CSV. Check input versions."
            )

    else:
        lines = expected

    # Reproduce the target-matching criterion of the encoder.
    pat = re.compile(rf"\b{term}\b", re.I)

    kept = [
        s for s in lines if pat.search(s)
    ]

    # Identify sentences belonging to the restricted publishers.
    allowed = set(
        d.loc[
            d.publisher.isin(panel),
            "raw_sent"
        ].str.strip()
    )

    mask = np.array(
        [s in allowed for s in kept],
        dtype=bool
    )

    # Load previously computed XL-LEXEME embeddings.
    vec = np.loadtxt(
        xll,
        dtype=np.float32,
        ndmin=2
    )

    # Check sentence-to-embedding alignment.
    if vec.shape != (len(kept), 1024):
        raise ValueError(
            f"{label}: expected {len(kept)} x 1024 "
            f"after target filtering, found {vec.shape}."
        )

    # Remove invalid or zero vectors and L2-normalise.
    norms = np.linalg.norm(
        vec,
        axis=1,
        keepdims=True
    )

    valid = (
        np.isfinite(norms[:, 0])
        & (norms[:, 0] > 0)
    )

    vec = vec[valid] / norms[valid]
    mask = mask[valid]

    # Validate the original annual embedding pool.
    if len(vec) != ref.n_total:
        raise ValueError(
            f"{label}: {len(vec)} valid embeddings vs "
            f"{ref.n_total} in original results."
        )

    # Reproduce the original Breadth score and standard error.
    b, se = scores(vec, term, year)

    err = max(
        abs(b - ref.breadth),
        abs(se - ref.breadth_se)
    )

    if not np.isfinite(err) or err > 1e-7:
        raise ValueError(
            f"{label}: original score/SE failed validation "
            f"(error {err}). Check order, files and seed."
        )

    # Compute the publisher-restricted estimate.
    rows = []

    for condition, n, (m, e) in [
        ("baseline", len(vec), (b, se)),
        (
            "panel7",
            int(mask.sum()),
            scores(vec[mask], term, year)
        )
    ]:

        if not np.isfinite(e) or e <= 0:
            raise ValueError(
                f"{label}: invalid SE for {condition}"
            )

        rows.append(
            dict(
                target=term,
                year=year,
                condition=condition,
                n_total=n,
                breadth=m,
                breadth_se=e,
                baseline_error=err,
                order_source=(
                    "saved"
                    if raw.is_file()
                    else "reconstructed"
                )
            )
        )

    return rows


def main():

    # Identify the same seven publishers used in the
    # Sentiment and Intensity sensitivity analyses.
    audit = pd.read_csv(
        OUT / "publisher_coverage.csv",
        keep_default_na=False
    )

    panel = set(
        audit.loc[
            audit.years_either == 41,
            "publisher"
        ]
    )

    if len(panel) != 7:
        raise ValueError(
            "Expected the same seven labels selected "
            "across 1985-2025."
        )

    # Load the original annual reference estimates.
    refs = pd.read_csv(
        io.StringIO(REF)
    ).set_index(["target", "year"])

    rows = []

    for term in ["schizophrenia", "schizophrenic"]:

        f = ROOT / (
            f"{term}_US_News_sentences_cleaned_lemmatized.csv"
        )

        data = pd.read_csv(
            f,
            usecols=["year", "publisher", "raw_sent"],
            dtype=str,
            keep_default_na=False
        )

        data["year"] = pd.to_numeric(data.year)

        data["publisher"] = (
            data.publisher.str.split().str.join(" ")
        )

        # Restrict both conditions to 1985–2024.
        # The restricted schizophrenic corpus contained fewer
        # than 50 unique sentences in 2025.
        for yr in range(1985, 2025):

            if yr % 5 == 0:
                print("Checking", term, yr, flush=True)

            rows.extend(
                analyze(
                    term,
                    yr,
                    data[data.year == yr],
                    panel,
                    refs.loc[(term, yr)]
                )
            )

    result = pd.DataFrame(rows)

    dest = OUT / "publisher_breadth_1985_2024.csv"

    result.to_csv(dest, index=False)

    print(
        "All 80 baseline scores and SEs matched. Max error:",
        result.baseline_error.max()
    )

    print(
        "Years using reconstructed order:",
        int(
            (result.order_source == "reconstructed").sum() // 2
        )
    )

    print(
        result.groupby(
            ["target", "condition"]
        ).n_total.agg(["min", "max", "sum"])
    )

    print("Export for R:", dest)


if __name__ == "__main__":
    main()