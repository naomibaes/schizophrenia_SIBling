# statistical_analyses/98_results_digest.r
suppressPackageStartupMessages({
  library(tidyverse)
})

stats_dir <- "statistical_analyses/output/stats"
logs_dir  <- "statistical_analyses/output/logs"
dir.create(logs_dir, recursive = TRUE, showWarnings = FALSE)

must_exist <- function(path) {
  if (!file.exists(path)) stop("Missing file: ", path, call. = FALSE)
  path
}

fmt_p <- function(p) {
  ifelse(
    is.na(p), NA_character_,
    ifelse(p < 0.001, "<.001", sprintf("%.3f", p))
  )
}
fmt_num <- function(x, d = 6) {
  ifelse(is.na(x), NA_character_, sprintf(paste0("%.", d, "f"), x))
}

# ------------------------------------------------------------
# Read primary outputs
# ------------------------------------------------------------
rq1   <- read_csv(must_exist(file.path(stats_dir, "rq1_salience_trend.csv")), show_col_types = FALSE)
rq24  <- read_csv(must_exist(file.path(stats_dir, "rq2to4_dimensions_trend.csv")), show_col_types = FALSE)
rq24s <- read_csv(must_exist(file.path(stats_dir, "rq2to4_dimensions_trend_plus_salience.csv")), show_col_types = FALSE)
ardl  <- read_csv(must_exist(file.path(stats_dir, "rq6_ardl_results.csv")), show_col_types = FALSE)
diag  <- read_csv(must_exist(file.path(stats_dir, "rq6_ardl_diagnostics.csv")), show_col_types = FALSE)
comp  <- read_csv(must_exist(file.path(stats_dir, "supp_form_comparison.csv")), show_col_types = FALSE)
desc  <- read_csv(must_exist(file.path(stats_dir, "yearly_series_descriptives.csv")), show_col_types = FALSE)

# ------------------------------------------------------------
# Primary digest
# NOTE: current pipeline uses year_c in single-year units.
# ------------------------------------------------------------
rq1_year <- rq1 %>%
  filter(term == "year_c") %>%
  transmute(
    section = "RQ1 salience trend",
    form,
    metric = "log_salience",
    model = "AR1 GLS",
    term,
    estimate, std.error, p.value,
    note = "year_c slope (per year)"
  )

rq24_year <- rq24 %>%
  filter(term == "year_c") %>%
  transmute(
    section = "RQ2–RQ4 dimension trends",
    form, metric,
    model = "AR1 GLS",
    term,
    estimate, std.error, p.value,
    note = "year_c slope (per year)"
  )

rq24s_terms <- rq24s %>%
  filter(term %in% c("year_c", "log_salience")) %>%
  transmute(
    section = "Stage 2 trends + salience covariate",
    form, metric,
    model = "AR1 GLS + log_salience",
    term,
    estimate, std.error, p.value,
    note = ifelse(
      term == "year_c",
      "year_c slope (per year), controlling for salience",
      "log_salience covariate"
    )
  )

rq6_sal <- ardl %>%
  filter(str_detect(term, "log_salience")) %>%
  transmute(
    section = "RQ6 ARDL (salience precedes change)",
    form, metric,
    model = paste0("ARDL(p=", p_lag, ", q=", q_lag, "), HAC"),
    term,
    estimate,
    std.error = se_hac,
    p.value = p,
    note = paste0(
      "y=", y_transform,
      ", x=", x_transform,
      ", AIC=", fmt_num(AIC, 1)
    )
  )

rq6_diag <- diag %>%
  transmute(
    section = "RQ6 diagnostics",
    form, metric,
    model = paste0("ARDL(p=", p_lag, ", q=", q_lag, ")"),
    term = "diagnostics",
    estimate = NA_real_,
    std.error = NA_real_,
    p.value = NA_real_,
    note = paste0(
      "BG p=", fmt_p(bg_p),
      "; BP p=", fmt_p(bp_p),
      "; CUSUM p=", fmt_p(cusum_p)
    )
  )

comp_int <- comp %>%
  filter(str_detect(term, "year_c:form|form.*:year_c")) %>%
  transmute(
    section = "Supplement: lexical-form Year × Form",
    form = "stacked",
    metric,
    model = "AR1 GLS (within-form AR1)",
    term,
    estimate, std.error, p.value,
    note = "interaction: difference in slopes (per year)"
  )

# ------------------------------------------------------------
# Full-pool Breadth robustness digest (appendix)
# ------------------------------------------------------------
fullpool_trend_path <- file.path(stats_dir, "breadth_fullpool_trend.csv")
fullpool_stage2_path <- file.path(stats_dir, "breadth_fullpool_trend_plus_salience.csv")
fullpool_comp_path   <- file.path(stats_dir, "breadth_fullpool_form_comparison.csv")
fullpool_desc_path   <- file.path(stats_dir, "breadth_fullpool_descriptives.csv")

fullpool_digest <- tibble()

if (all(file.exists(c(
  fullpool_trend_path,
  fullpool_stage2_path,
  fullpool_comp_path,
  fullpool_desc_path
)))) {
  fp1 <- read_csv(fullpool_trend_path, show_col_types = FALSE)
  fp2 <- read_csv(fullpool_stage2_path, show_col_types = FALSE)
  fpc <- read_csv(fullpool_comp_path, show_col_types = FALSE)

  fp1_year <- fp1 %>%
    filter(term == "year_c") %>%
    transmute(
      section = "Appendix: full-pool Breadth robustness",
      form,
      metric = "breadth",
      model = "full-pool AR1 GLS",
      term,
      estimate, std.error, p.value,
      note = "all annual contexts; year_c slope (per year)"
    )

  fp2_terms <- fp2 %>%
    filter(term %in% c("year_c", "log_salience")) %>%
    transmute(
      section = "Appendix: full-pool Breadth + salience",
      form,
      metric = "breadth",
      model = "full-pool AR1 GLS + log_salience",
      term,
      estimate, std.error, p.value,
      note = ifelse(
        term == "year_c",
        "all annual contexts; year slope controlling for salience",
        "all annual contexts; log_salience covariate"
      )
    )

  fpc_int <- fpc %>%
    filter(str_detect(term, "year_c:form|form.*:year_c")) %>%
    transmute(
      section = "Appendix: full-pool Breadth Year × Form",
      form = "stacked",
      metric = "breadth",
      model = "full-pool AR1 GLS (within-form AR1)",
      term,
      estimate, std.error, p.value,
      note = "all annual contexts; difference in slopes (per year)"
    )

  fullpool_digest <- bind_rows(fp1_year, fp2_terms, fpc_int)
}

digest <- bind_rows(
  rq1_year,
  rq24_year,
  rq24s_terms,
  rq6_sal,
  rq6_diag,
  comp_int,
  fullpool_digest
) %>%
  mutate(
    estimate_fmt = fmt_num(estimate, 6),
    se_fmt = fmt_num(std.error, 6),
    p_fmt = fmt_p(p.value)
  )

write_csv(digest, file.path(stats_dir, "results_digest.csv"))

txt_path <- file.path(logs_dir, "results_digest.txt")
sink(txt_path)

cat("SIBling schizophrenia case study — RESULTS DIGEST\n")
cat("Generated:", format(Sys.time()), "\n\n")

cat("=== PRIMARY yearly-series descriptives ===\n")
print(desc %>% arrange(metric, form))
cat("\n")

cat("=== RQ1: Salience trend ===\n")
print(digest %>%
        filter(section == "RQ1 salience trend") %>%
        select(form, metric, term, estimate_fmt, se_fmt, p_fmt, note))
cat("\n")

cat("=== RQ2–RQ4: PRIMARY dimension trends ===\n")
cat("Breadth here is the frequency-balanced 50 x 10 annual estimator.\n")
print(digest %>%
        filter(section == "RQ2–RQ4 dimension trends") %>%
        select(form, metric, term, estimate_fmt, se_fmt, p_fmt, note) %>%
        arrange(metric, form))
cat("\n")

cat("=== Stage 2: PRIMARY dimension trends controlling for salience ===\n")
print(digest %>%
        filter(section == "Stage 2 trends + salience covariate") %>%
        select(form, metric, term, estimate_fmt, se_fmt, p_fmt, note) %>%
        arrange(metric, form, term))
cat("\n")

cat("=== Supplement: lexical-form Year × Form interaction ===\n")
print(digest %>%
        filter(section == "Supplement: lexical-form Year × Form") %>%
        select(metric, term, estimate_fmt, se_fmt, p_fmt, note))
cat("\n")

cat("=== Appendix: FULL-POOL Breadth robustness ===\n")
if (nrow(fullpool_digest) == 0) {
  cat("Full-pool robustness outputs not found; run 04_breadth_fullpool_robustness.r.\n")
} else {
  print(digest %>%
          filter(str_detect(section, "^Appendix: full-pool Breadth")) %>%
          select(section, form, term, estimate_fmt, se_fmt, p_fmt, note) %>%
          arrange(section, form, term))
}
cat("\n")

cat("=== RQ6: ARDL (lagged salience terms; HAC SE) ===\n")
print(digest %>%
        filter(section == "RQ6 ARDL (salience precedes change)") %>%
        select(form, metric, model, term, estimate_fmt, se_fmt, p_fmt, note) %>%
        arrange(metric, form))
cat("\n")

cat("=== RQ6: Diagnostics summary ===\n")
print(digest %>%
        filter(section == "RQ6 diagnostics") %>%
        select(form, metric, model, note) %>%
        arrange(metric, form))

sink()

cat("Done.\n")
cat("See:\n")
cat("  -", file.path(stats_dir, "results_digest.csv"), "\n")
cat("  -", txt_path, "\n")
