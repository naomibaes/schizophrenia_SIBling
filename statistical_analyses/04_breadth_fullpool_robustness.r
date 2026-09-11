suppressPackageStartupMessages({
  library(tidyverse)
  library(nlme)
})

# ------------------------------------------------------------
# Full-pool Breadth robustness analysis
#
# PRIMARY analysis is handled by 00_build_panel.r + 01_gls_trends.r
# and uses 50 sentences x 10 draws per form/year.
#
# This script reproduces the former primary Breadth analysis using
# ALL available target-containing sentences within each year.
# These results are intended for the appendix as a robustness check.
# ------------------------------------------------------------

dir.create("statistical_analyses/output/stats", recursive = TRUE, showWarnings = FALSE)
dir.create("statistical_analyses/output/logs",  recursive = TRUE, showWarnings = FALSE)

main_panel_path <- "statistical_analyses/output/stats/yearly_panel_stacked.csv"
if (!file.exists(main_panel_path)) {
  stop("Primary panel not found. Run statistical_analyses/00_build_panel.r first.")
}

cfg <- tribble(
  ~form,            ~breadth_file,
  "schizophrenia",  "output/SIB_trends/breadth_scores_schizophrenia_yearly_all_boot200_1985_2025.csv",
  "schizophrenic",  "output/SIB_trends/breadth_scores_schizophrenic_yearly_all_boot200_1985_2025.csv"
)

missing <- cfg %>%
  mutate(exists = file.exists(breadth_file)) %>%
  filter(!exists)

if (nrow(missing) > 0) {
  cat("\nMissing full-pool Breadth robustness inputs:\n")
  print(missing %>% select(form, breadth_file))
  stop("Full-pool robustness files are missing.")
}

# Use the already-built primary panel only to obtain the matching
# log-salience covariate; Breadth itself comes from the old full-pool files.
salience_panel <- read_csv(main_panel_path, show_col_types = FALSE) %>%
  select(form, year, log_salience)

read_fullpool <- function(form, breadth_file) {
  b <- read_csv(breadth_file, show_col_types = FALSE)

  required <- c("year", "cosine_dissim_mean", "breadth_boot_se")
  missing_cols <- setdiff(required, names(b))
  if (length(missing_cols) > 0) {
    stop(
      "Full-pool Breadth file ", breadth_file,
      " is missing required columns: ",
      paste(missing_cols, collapse = ", ")
    )
  }

  b %>%
    transmute(
      form = form,
      year,
      breadth = cosine_dissim_mean,
      breadth_se = breadth_boot_se
    )
}

df <- pmap_dfr(cfg, read_fullpool) %>%
  left_join(salience_panel, by = c("form", "year")) %>%
  filter(year >= 1985, year <= 2025) %>%
  mutate(year_c = year - min(year, na.rm = TRUE)) %>%
  arrange(form, year)

if (anyNA(df$breadth) || anyNA(df$breadth_se) || anyNA(df$log_salience)) {
  stop("Missing values after constructing the full-pool robustness panel.")
}

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
tidy_gls <- function(model) {
  tt <- summary(model)$tTable
  out <- as.data.frame(tt)
  out <- tibble::rownames_to_column(out, var = "term")
  names(out) <- c("term", "estimate", "std.error", "statistic", "p.value")
  tibble::as_tibble(out)
}

get_ar1_phi <- function(model) {
  cs <- model$modelStruct$corStruct
  if (is.null(cs)) return(NA_real_)
  as.numeric(coef(cs, unconstrained = FALSE))
}

fit_gls <- function(data, formula, method = "REML", grouped = FALSE) {
  cor_spec <- if (grouped) {
    corAR1(form = ~ year | form)
  } else {
    corAR1(form = ~ year)
  }

  gls(
    formula,
    data = data,
    correlation = cor_spec,
    weights = varFixed(~ I(breadth_se^2)),
    method = method,
    na.action = na.omit
  )
}

safe_fit <- function(...) {
  tryCatch(fit_gls(...), error = function(e) NULL)
}

fit_and_test_quadratic <- function(data, add_salience = FALSE, tag = "") {
  if (!add_salience) {
    f_lin  <- breadth ~ year_c
    f_quad <- breadth ~ year_c + I(year_c^2)
  } else {
    f_lin  <- breadth ~ year_c + log_salience
    f_quad <- breadth ~ year_c + I(year_c^2) + log_salience
  }

  m_lin_ml  <- safe_fit(data, f_lin,  method = "ML")
  m_quad_ml <- safe_fit(data, f_quad, method = "ML")

  lrt_p <- NA_real_
  delta_aic <- NA_real_

  if (!is.null(m_lin_ml) && !is.null(m_quad_ml)) {
    aa <- tryCatch(anova(m_lin_ml, m_quad_ml), error = function(e) NULL)
    if (!is.null(aa) && nrow(aa) >= 2 && "p-value" %in% names(aa)) {
      lrt_p <- suppressWarnings(as.numeric(aa[2, "p-value"]))
    }
    delta_aic <- AIC(m_quad_ml) - AIC(m_lin_ml)
  }

  m_quad_reml <- safe_fit(data, f_quad, method = "REML")
  if (is.null(m_quad_reml)) {
    return(tibble(
      term = NA_character_, estimate = NA_real_, std.error = NA_real_,
      statistic = NA_real_, p.value = NA_real_,
      quad_lrt_p = lrt_p, delta_AIC = delta_aic,
      phi_ar1 = NA_real_, model = tag
    ))
  }

  tidy_gls(m_quad_reml) %>%
    mutate(
      quad_lrt_p = lrt_p,
      delta_AIC = delta_aic,
      phi_ar1 = get_ar1_phi(m_quad_reml),
      model = tag
    )
}

# ------------------------------------------------------------
# Descriptives
# ------------------------------------------------------------
descriptives <- df %>%
  group_by(form) %>%
  summarise(
    n_points = n(),
    mean = mean(breadth),
    sd = sd(breadth),
    min = min(breadth),
    max = max(breadth),
    start_value = breadth[which.min(year)],
    end_value = breadth[which.max(year)],
    net_change = end_value - start_value,
    mean_se = mean(breadth_se),
    .groups = "drop"
  )

write_csv(
  df,
  "statistical_analyses/output/stats/breadth_fullpool_yearly_panel.csv"
)
write_csv(
  descriptives,
  "statistical_analyses/output/stats/breadth_fullpool_descriptives.csv"
)

# ------------------------------------------------------------
# Separate-form models: Stage 1 and Stage 2
# ------------------------------------------------------------
stage1_linear <- df %>%
  group_by(form) %>%
  group_modify(~{
    m <- fit_gls(.x, breadth ~ year_c, method = "REML")
    tidy_gls(m) %>%
      mutate(
        model = "fullpool_trend_AR1_linear",
        phi_ar1 = get_ar1_phi(m)
      )
  }) %>%
  ungroup()

stage1_quad <- df %>%
  group_by(form) %>%
  group_modify(~{
    fit_and_test_quadratic(
      .x,
      add_salience = FALSE,
      tag = "fullpool_trend_AR1_quadratic"
    )
  }) %>%
  ungroup()

stage2_linear <- df %>%
  group_by(form) %>%
  group_modify(~{
    m <- fit_gls(.x, breadth ~ year_c + log_salience, method = "REML")
    tidy_gls(m) %>%
      mutate(
        model = "fullpool_trend_plus_salience_AR1_linear",
        phi_ar1 = get_ar1_phi(m)
      )
  }) %>%
  ungroup()

stage2_quad <- df %>%
  group_by(form) %>%
  group_modify(~{
    fit_and_test_quadratic(
      .x,
      add_salience = TRUE,
      tag = "fullpool_trend_plus_salience_AR1_quadratic"
    )
  }) %>%
  ungroup()

write_csv(
  stage1_linear,
  "statistical_analyses/output/stats/breadth_fullpool_trend.csv"
)
write_csv(
  stage1_quad,
  "statistical_analyses/output/stats/breadth_fullpool_trend_quadratic.csv"
)
write_csv(
  stage2_linear,
  "statistical_analyses/output/stats/breadth_fullpool_trend_plus_salience.csv"
)
write_csv(
  stage2_quad,
  "statistical_analyses/output/stats/breadth_fullpool_trend_plus_salience_quadratic.csv"
)

# ------------------------------------------------------------
# Pooled Year x Form comparison
# ------------------------------------------------------------
m_comp <- fit_gls(
  df,
  breadth ~ year_c * form,
  method = "REML",
  grouped = TRUE
)

form_comp <- tidy_gls(m_comp) %>%
  mutate(
    metric = "breadth",
    model = "fullpool_year_c_by_form_AR1",
    phi_ar1 = get_ar1_phi(m_comp)
  )

write_csv(
  form_comp,
  "statistical_analyses/output/stats/breadth_fullpool_form_comparison.csv"
)

# ------------------------------------------------------------
# Log
# ------------------------------------------------------------
sink("statistical_analyses/output/logs/04_breadth_fullpool_robustness.txt")
cat("=== Full-pool Breadth robustness check ===\n\n")
cat("Primary Breadth is 50 x 10; this script reproduces the former all-context annual estimator.\n\n")

cat("Descriptives:\n")
print(descriptives)

cat("\nStage 1 linear models:\n")
print(stage1_linear)

cat("\nStage 1 quadratic comparisons:\n")
print(stage1_quad)

cat("\nStage 2 linear models (+ log salience):\n")
print(stage2_linear)

cat("\nStage 2 quadratic comparisons (+ log salience):\n")
print(stage2_quad)

cat("\nPooled Year x Form comparison:\n")
print(form_comp)
sink()

cat("Wrote full-pool Breadth robustness outputs to statistical_analyses/output/stats/\n")
