# SIBling schizophrenia case study

This repository contains code, selected examples, aggregate results, and
documentation for a SIBling case study of historical changes in the
representation of *schizophrenia* and *schizophrenic* in U.S. news media.

## Analysis scope

The primary SIB indices are:

1. valence;
2. arousal; and
3. breadth.

Salience (relative frequency) is a complementary analysis and is not itself a
SIB index. AMOD and distinctive-word analyses are also retained as
complementary analyses. NRC-VAD analyses are robustness checks; Warriner norms
are the primary affect measure.

The primary breadth specification is the annual 1985–2025 analysis using 50
sampled sentences per year and 10 replicate samples. Other breadth
specifications, including uncapped, binned, capped, bootstrap, and
frequency-controlled variants, are retained as robustness analyses.

## Data and licensing

The `input/` directory contains intentionally selected example and test
exports. These examples may contain article text, headlines, document bodies,
sentences, or context windows. Their presence does **not** represent the
complete licensed corpus used in the project.

The complete ProQuest/TDM Studio corpus is unavailable from this repository.
Users who are licensed to access the source data may reproduce the processing
stages using the documented input schema and their own local export. Do not
infer that the repository examples are a complete or unbiased corpus.

## Repository status

The repository is being reorganised incrementally. During the first phase,
existing scripts and outputs remain in their original locations. The planned
public structure is:

```text
data/examples/                 selected input examples
data/schemas/                  expected input and output schemas
src/corpus_processing/         portable corpus preparation scripts
src/sib_indices/valence_arousal/primary affect indices
src/sib_indices/breadth/       primary and breadth variants
src/complementary/             salience, AMOD, and distinctive words
src/robustness/                NRC and other validation analyses
src/statistics/                R statistical analyses
src/plotting/                  figure-generation scripts
notebooks/                     portable final, validation, and exploratory notebooks
archive/tdm_studio/            unchanged historical TDM Studio notebooks
environments/                  portable and historical environment specifications
results/                       curated primary, robustness, complementary, and statistical outputs
```

The original TDM Studio notebooks will be preserved unchanged for provenance.
Portable scripts will be added separately and checked against those originals
where practical.

## Processing overview

The intended execution order is:

1. obtain a licensed local corpus export;
2. convert and clean corpus records;
3. extract target sentences;
4. lemmatize sentences and create yearly co-occurrences;
5. compute valence/arousal and breadth;
6. compute complementary salience, AMOD, and distinctive-word analyses;
7. run NRC and other robustness analyses;
8. build the annual statistical panel;
9. run the R trend, dynamic, and form-comparison analyses;
10. regenerate selected tables and figures.

Commands and paths will be stabilised as scripts are moved in later batches.

## Results

The cleaned repository will provisionally retain:

- primary annual valence, arousal, and breadth results;
- all labelled breadth variants;
- complementary salience, AMOD, and distinctive-word aggregates;
- NRC and other small robustness outputs;
- plausible final-looking figures until the manuscript defines the definitive
  publication subset;
- small statistical tables and diagnostics.

Temporary, clearly duplicated, and exploratory outputs will not be moved into
the curated results tree during the first output reorganisation. They will be
listed for later manual review rather than deleted.

## Environments

See [`environments/README.md`](environments/README.md). Historical TDM Studio,
SageMaker, GPU, and Breadth environment information is preserved separately
from the proposed portable environments.

The supported versions are not yet historical claims. Python 3.10 is confirmed
in the existing Breadth export. A compatible public Python environment and a
separate Breadth environment will be tested before final specifications are
published. The R package set is documented from the existing statistical
scripts; the tested R version will be recorded later.

## Citation

The citation details will be added when the manuscript and supplementary
materials are finalised.
