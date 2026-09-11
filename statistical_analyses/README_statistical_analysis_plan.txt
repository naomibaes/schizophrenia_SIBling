SIBling schizophrenia case study — statistical analysis pipeline
UPDATED: 2026-09-09

PRIMARY BREADTH
---------------
The primary Breadth input is the actual 50 x 10 estimator used in the project:

- 50 target-containing sentences per draw
- 10 draws per lexical form/year
- sampling without replacement within each draw
- complete annual pool restored before the next draw
- annual point estimate = mean of the 10 draw-level Breadth scores
- breadth_rep_sd = SD across the 10 scores
- breadth_rep_se = breadth_rep_sd / sqrt(10)
- 95% t interval around the mean with df = 9

Primary input files:
  output/SIB_trends/breadth_scores_schizophrenia_yearly_n50_rep10_1985_2025.csv
  output/SIB_trends/breadth_scores_schizophrenic_yearly_n50_rep10_1985_2025.csv

00_build_panel.r maps:
  breadth    <- breadth_score
  breadth_se <- breadth_rep_se

The main inverse-variance-weighted GLS models therefore use the SE of the
mean across the 10 repeated frequency-balanced Breadth estimates.

ROBUSTNESS BREADTH
------------------
The former primary all-context annual Breadth analysis is retained as a
separate appendix robustness check.

Inputs:
  output/SIB_trends/breadth_scores_schizophrenia_yearly_all_boot200_1985_2025.csv
  output/SIB_trends/breadth_scores_schizophrenic_yearly_all_boot200_1985_2025.csv

04_breadth_fullpool_robustness.r reproduces:
- full-pool descriptives
- linear trend models
- linear-vs-quadratic model comparisons
- media-attention-adjusted models
- pooled Year x Form comparison

PIPELINE
--------
00_build_panel.r
  Builds main panel with 50x10 Breadth.

01_gls_trends.r
  Main AR(1) GLS analyses. No structural change required.

02_ardl.r
  Uses the same primary panel; Breadth therefore switches automatically
  to the 50x10 annual estimator.

03_form_comparison.r
  Uses the primary panel and explicitly checks breadth/breadth_se.

04_breadth_fullpool_robustness.r
  Appendix robustness using all annual contexts.

98_results_digest.r
  Uses the current year_c term names (single-year units) and reports
  primary and appendix Breadth analyses separately.

99_run_all.r
  Runs 00 -> 01 -> 02 -> 03 -> 04 -> 98.

RUN
---
From the repository root:

  Rscript statistical_analyses/99_run_all.r

Then inspect:
  statistical_analyses/output/logs/00_build_panel_sanity.txt
  statistical_analyses/output/logs/01_gls_trends_summaries.txt
  statistical_analyses/output/logs/04_breadth_fullpool_robustness.txt
  statistical_analyses/output/logs/results_digest.txt

MANUSCRIPT INTERPRETATION
-------------------------
Primary Breadth uncertainty should be described as variability across the
10 repeated fixed-size samples, with the standard error of their mean and a
t-based 95% interval (df = 9).

Do NOT describe the primary Breadth interval as a 500-repeat nested
resampling interval; that belonged to a different script version.
