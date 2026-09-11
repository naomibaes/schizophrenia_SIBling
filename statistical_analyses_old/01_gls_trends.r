suppressPackageStartupMessages({
  library(tidyverse)
  library(nlme)
})

# ------------------------------------------------------------
# Output dirs (analysis products live under statistical_analyses/)
# ------------------------------------------------------------
dir.create("statistical_analyses/output/logs",  recursive = TRUE, showWarnings = FALSE)
dir.create("statistical_analyses/output/stats", recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# Read panel
# ------------------------------------------------------------
panel_path <- "statistical_analyses/output/stats/yearly_panel_stacked.csv"
if (!file.exists(panel_path)) {
  stop("Panel not found at: ", panel_path, "\nRun statistical_analyses/00_build_panel.r first.")
}
df <- read_csv(panel_path, show_col_types = FALSE)

# Fail-fast column check
need_cols <- c("form", "year", "log_salience",
               "valence", "valence_se", "arousal", "arousal_se", "breadth", "breadth_se")
missing_cols <- setdiff(need_cols, names(df))
if (length(missing_cols) > 0) {
  stop("Panel is missing required columns: ", paste(missing_cols, collapse = ", "))
}

# ------------------------------------------------------------
# Center year in single-year units
# Intercept now corresponds to the first year in the series
# ------------------------------------------------------------
year0 <- min(df$year, na.rm = TRUE)
df <- df %>%
  mutate(year_c = year - year0)

# ------------------------------------------------------------
# Tidy helper for nlme::gls objects (broom::tidy() doesn't work)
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

# ------------------------------------------------------------
# GLS helper (AR1 within each form)
# ------------------------------------------------------------
fit_gls <- function(data, formula, se_col = NULL, method = "REML") {
  w <- NULL
  if (!is.null(se_col)) {
    # nlme uses variance weights; varFixed(~ se^2) implies weights ~ 1/se^2
    w <- varFixed(as.formula(paste0("~ I(", se_col, "^2)")))
  }
  gls(
    formula,
    data = data,
    correlation = corAR1(form = ~ year),
    weights = w,
    method = method,
    na.action = na.omit
  )
}

safe_fit_gls <- function(...) {
  tryCatch(
    fit_gls(...),
    error = function(e) NULL
  )
}

# ------------------------------------------------------------
# Quadratic comparison helper:
# - compare linear vs quadratic using ML (LRT + ΔAIC)
# - report coefficients from quadratic REML model
# ------------------------------------------------------------
fit_and_test_quadratic <- function(data, y, se_col = NULL, add_salience = FALSE, tag = "") {

  # Build formulas: all fixed-effects models use centered year
  if (!add_salience) {
    f_lin  <- as.formula(paste0(y, " ~ year_c"))
    f_quad <- as.formula(paste0(y, " ~ year_c + I(year_c^2)"))
  } else {
    f_lin  <- as.formula(paste0(y, " ~ year_c + log_salience"))
    f_quad <- as.formula(paste0(y, " ~ year_c + I(year_c^2) + log_salience"))
  }

  # ML fits for model comparison
  m_lin_ml  <- safe_fit_gls(data = data, formula = f_lin,  se_col = se_col, method = "ML")
  m_quad_ml <- safe_fit_gls(data = data, formula = f_quad, se_col = se_col, method = "ML")

  lrt_p <- NA_real_
  delta_aic <- NA_real_

  if (!is.null(m_lin_ml) && !is.null(m_quad_ml)) {
    aa <- tryCatch(anova(m_lin_ml, m_quad_ml), error = function(e) NULL)
    if (!is.null(aa) && nrow(aa) >= 2 && "p-value" %in% names(aa)) {
      lrt_p <- suppressWarnings(as.numeric(aa[2, "p-value"]))
    }
    delta_aic <- AIC(m_quad_ml) - AIC(m_lin_ml)  # negative => quadratic better
  }

  # REML fit for final coefficient table
  m_quad_reml <- safe_fit_gls(data = data, formula = f_quad, se_col = se_col, method = "REML")
  if (is.null(m_quad_reml)) {
    return(tibble(
      term = NA_character_, estimate = NA_real_, std.error = NA_real_,
      statistic = NA_real_, p.value = NA_real_,
      quad_lrt_p = lrt_p, delta_AIC = delta_aic,
      phi_ar1 = NA_real_, model = tag
    ))
  }

  phi <- get_ar1_phi(m_quad_reml)

  tidy_gls(m_quad_reml) %>%
    mutate(
      quad_lrt_p = lrt_p,
      delta_AIC  = delta_aic,
      phi_ar1    = phi,
      model      = tag
    )
}

# ------------------------------------------------------------
# RQ1: salience trend (linear) + quadratic test
# All fixed-effects models now use centered year (year_c)
# ------------------------------------------------------------
rq1_linear <- df %>%
  group_by(form) %>%
  group_modify(~{
    m <- fit_gls(.x, log_salience ~ year_c, se_col = NULL, method = "REML")
    phi <- get_ar1_phi(m)
    tidy_gls(m) %>%
      mutate(model = "RQ1_salience_trend_linear", phi_ar1 = phi)
  }) %>%
  ungroup()

write_csv(rq1_linear, "statistical_analyses/output/stats/rq1_salience_trend.csv")

rq1_quadratic <- df %>%
  group_by(form) %>%
  group_modify(~{
    fit_and_test_quadratic(
      data = .x,
      y = "log_salience",
      se_col = NULL,
      add_salience = FALSE,
      tag = "RQ1_salience_trend_quadratic"
    )
  }) %>%
  ungroup()

write_csv(rq1_quadratic, "statistical_analyses/output/stats/rq1_salience_trend_quadratic.csv")

# ------------------------------------------------------------
# RQ2–RQ4: dimension trends (Stage 1) & Stage 2 (+ salience)
# + quadratic versions for both stages
# ------------------------------------------------------------
metrics <- tribble(
  ~metric,   ~se,
  "valence", "valence_se",
  "arousal", "arousal_se",
  "breadth", "breadth_se"
)

run_dimension_models_linear <- function(add_salience = FALSE) {
  df %>%
    group_by(form) %>%
    group_modify(~{
      map_dfr(seq_len(nrow(metrics)), function(i) {
        y  <- metrics$metric[i]
        se <- metrics$se[i]

        f <- if (!add_salience) {
          as.formula(paste0(y, " ~ year_c"))
        } else {
          as.formula(paste0(y, " ~ year_c + log_salience"))
        }

        m <- fit_gls(.x, f, se_col = se, method = "REML")
        phi <- get_ar1_phi(m)

        tidy_gls(m) %>%
          mutate(
            metric = y,
            model = if (!add_salience) "trend_AR1_linear" else "trend_plus_salience_AR1_linear",
            phi_ar1 = phi
          )
      })
    }) %>%
    ungroup()
}

run_dimension_models_quadratic <- function(add_salience = FALSE) {
  df %>%
    group_by(form) %>%
    group_modify(~{
      map_dfr(seq_len(nrow(metrics)), function(i) {
        y  <- metrics$metric[i]
        se <- metrics$se[i]

        out <- fit_and_test_quadratic(
          data = .x,
          y = y,
          se_col = se,
          add_salience = add_salience,
          tag = if (!add_salience) "trend_AR1_quadratic" else "trend_plus_salience_AR1_quadratic"
        )

        out %>% mutate(metric = y)
      })
    }) %>%
    ungroup()
}

# Stage 1 (linear + quadratic)
rq2to4_stage1_linear    <- run_dimension_models_linear(add_salience = FALSE)
rq2to4_stage1_quadratic <- run_dimension_models_quadratic(add_salience = FALSE)

write_csv(rq2to4_stage1_linear,    "statistical_analyses/output/stats/rq2to4_dimensions_trend.csv")
write_csv(rq2to4_stage1_quadratic, "statistical_analyses/output/stats/rq2to4_dimensions_trend_quadratic.csv")

# Stage 2 (+ salience; linear + quadratic)
rq2to4_stage2_linear    <- run_dimension_models_linear(add_salience = TRUE)
rq2to4_stage2_quadratic <- run_dimension_models_quadratic(add_salience = TRUE)

write_csv(rq2to4_stage2_linear,    "statistical_analyses/output/stats/rq2to4_dimensions_trend_plus_salience.csv")
write_csv(rq2to4_stage2_quadratic, "statistical_analyses/output/stats/rq2to4_dimensions_trend_plus_salience_quadratic.csv")

# ------------------------------------------------------------
# Logs
# ------------------------------------------------------------
sink("statistical_analyses/output/logs/01_gls_trends_summaries.txt")
cat("=== RQ1: salience trends (AR1 GLS; centered year in single-year units) — linear ===\n")
print(rq1_linear)

cat("\n=== RQ1: salience trends (AR1 GLS; centered year in single-year units) — quadratic (ML test + REML coefs) ===\n")
print(rq1_quadratic)

cat("\n=== RQ2–RQ4: dimension trends (Stage 1: AR1 GLS; centered year in single-year units) — linear ===\n")
print(rq2to4_stage1_linear)

cat("\n=== RQ2–RQ4: dimension trends (Stage 1: AR1 GLS; centered year in single-year units) — quadratic (ML test + REML coefs) ===\n")
print(rq2to4_stage1_quadratic)

cat("\n=== RQ2–RQ4: + salience covariate (Stage 2: AR1 GLS; centered year in single-year units) — linear ===\n")
print(rq2to4_stage2_linear)

cat("\n=== RQ2–RQ4: + salience covariate (Stage 2: AR1 GLS; centered year in single-year units) — quadratic (ML test + REML coefs) ===\n")
print(rq2to4_stage2_quadratic)
sink()

cat("Wrote GLS outputs (linear + quadratic) to statistical_analyses/output/stats/ and logs to statistical_analyses/output/logs/\n")