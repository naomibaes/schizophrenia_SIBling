# Environment plan

This directory distinguishes versions observed in the project files from
versions recommended for a future public reproduction environment.

## Confirmed historical information

- The existing Breadth environment export specifies Python 3.10.19.
- Notebook metadata uses project-specific conda kernels, including
  `conda_my_py`.
- Historical notebooks reference TDM Studio/SageMaker Linux paths.
- The project used CPU spaCy processing, scientific Python analyses, and
  separate GPU-backed transformer workflows.
- The R statistical scripts require `tidyverse`, `nlme`, `zoo`, `dynlm`,
  `tseries`, `lmtest`, `sandwich`, and `strucchange`.

These observations document the supplied files; they do not claim that every
historical run used the same versions.

## Proposed environment split

### Public Python environment

First test whether one Python 3.10 environment can support:

- corpus processing;
- spaCy lemmatization;
- Warriner valence/arousal;
- NRC robustness;
- salience, AMOD, and distinctive-word analyses; and
- plotting and aggregate result generation.

The minimum package families are pandas, NumPy, SciPy, statsmodels, tqdm,
matplotlib, seaborn, spaCy, and Jupyter. `pyarrow` is included only where the
scripts require it.

### Breadth environment

Keep a separate Breadth environment if its sampling, embedding, transformer,
or GPU dependencies cannot be installed compatibly with the public Python
environment. The historical Breadth export is retained as provenance and will
not be treated as a portable specification without testing.

### Historical GPU environment

Preserve the existing GPU/PyTorch information for provenance. It should not be
the default installation path because it contains platform-specific and
TDM-specific assumptions.

### R environment

The R environment will specify the packages used by the statistical scripts.
No historical R version is currently asserted. A tested current R version will
be recorded after the statistical pipeline is validated.

## Version policy

Versions marked as confirmed must come from repository metadata or environment
exports. Versions marked as recommended will be tested during a later
implementation batch. No historical version will be invented, and environment
standardisation must not change analysis logic.
