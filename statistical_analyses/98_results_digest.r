# statistical_analyses/98_results_digest.R
suppressPackageStartupMessages({
  library(tidyverse)
})

stats_dir <- "statistical_analyses/output/stats"
logs_dir  <- "statistical_analyses/output/logs"
dir.create(logs_dir, recursive = TRUE, showWarnings = FALSE)

# ---------- helpers ----------
must_exist <- function(path) {
  if (!file.exists(path)) stop("Missing file: ", path, call. = FALSE)
  path
}

read_stats <- function(fname) read_csv(file.path(stats_dir, fname), show_col_types = FALSE)

fmt_p <- function(p) {
  ifelse(is.na(p), NA_character_,
         ifelse(p < 0.001, "<.001", sprintf("%.3f", p)))
}
fmt_num <- function(x, d=3) ifelse(is.na(x), NA_character_, sprintf(paste0("%.", d, "f"), x))

# Pull a single coefficient row (common pattern across your tidy outputs)
pick_term <- function(df, term_pattern) {
  df %>% filter(str_detect(term, term_pattern))
}

# ---------- read inputs ----------
rq1_path   <- must_exist(file.path(stats_dir, "rq1_salience_trend.csv"))
rq24_path  <- must_exist(file.path(stats_dir, "rq2to4_dimensions_trend.csv"))
rq24s_path <- must_exist(file.path(stats_dir, "rq2to4_dimensions_trend_plus_salience.csv"))
ardl_path  <- must_exist(file.path(stats_dir, "rq6_ardl_results.csv"))
diag_path  <- must_exist(file.path(stats_dir, "rq6_ardl_diagnostics.csv"))
comp_path  <- must_exist(file.path(stats_dir, "supp_form_comparison.csv"))

rq1   <- read_csv(rq1_path, show_col_types = FALSE)
rq24  <- read_csv(rq24_path, show_col_types = FALSE)
rq24s <- read_csv(rq24s_path, show_col_types = FALSE)
ardl  <- read_csv(ardl_path, show_col_types = FALSE)
diag  <- read_csv(diag_path, show_col_types = FALSE)
comp  <- read_csv(comp_path, show_col_types = FALSE)

# ---------- RQ1 digest ----------
rq1_year <- rq1 %>%
  filter(term == "year_dec") %>%
  transmute(
    section = "RQ1 salience trend",
    form, metric = "log_salience",
    model = "AR1 GLS",
    term,
    estimate, std.error, p.value,
    note = "year_dec slope (per decade)"
  )

# ---------- RQ2–RQ4 digest (Stage 1: trends) ----------
rq24_year <- rq24 %>%
  filter(term == "year_dec") %>%
  transmute(
    section = "RQ2–RQ4 dimension trends",
    form, metric,
    model = "AR1 GLS",
    term,
    estimate, std.error, p.value,
    note = "year_dec slope (per decade)"
  )

# ---------- Stage 2 digest (trend + salience covariate) ----------
rq24s_year <- rq24s %>%
  filter(term %in% c("year_dec", "log_salience")) %>%
  transmute(
    section = "Stage 2 trends + salience covariate",
    form, metric,
    model = "AR1 GLS + log_salience",
    term,
    estimate, std.error, p.value,
    note = ifelse(term == "year_dec",
                  "year_dec slope (per decade), controlling for salience",
                  "log_salience covariate")
  )

# ---------- RQ6 ARDL digest ----------
# Keep only coefficients involving lagged salience (term names vary; match 'log_salience')
rq6_sal <- ardl %>%
  filter(str_detect(term, "log_salience")) %>%
  transmute(
    section = "RQ6 ARDL (salience precedes change)",
    form, metric,
    model = paste0("ARDL(p=", p_lag, ", q=", q_lag, "), HAC"),
    term,
    estimate = estimate,
    std.error = se_hac,
    p.value = p,
    note = paste0("y=", y_transform, ", x=", x_transform, ", AIC=", fmt_num(AIC, 1))
  )

rq6_diag <- diag %>%
  transmute(
    section = "RQ6 diagnostics",
    form, metric,
    model = paste0("ARDL(p=", p_lag, ", q=", q_lag, ")"),
    term = "diagnostics",
    estimate = NA_real_, std.error = NA_real_, p.value = NA_real_,
    note = paste0("BG p=", fmt_p(bg_p), "; BP p=", fmt_p(bp_p), "; CUSUM p=", fmt_p(cusum_p))
  )

# ---------- Form comparison digest ----------
# Interaction term naming can vary; safest is "year_dec:form" pattern
comp_int <- comp %>%
  filter(str_detect(term, "year_dec:form")) %>%
  transmute(
    section = "Supplement: noun vs adjective (Year × Form)",
    form = "stacked",
    metric,
    model = "AR1 GLS (within-form AR1)",
    term,
    estimate, std.error, p.value,
    note = "interaction: difference in slopes (per decade)"
  )

# ---------- combine ----------
digest <- bind_rows(
  rq1_year,
  rq24_year,
  rq24s_year,
  rq6_sal,
  rq6_diag,
  comp_int
) %>%
  mutate(
    estimate_fmt = fmt_num(estimate, 3),
    se_fmt = fmt_num(std.error, 3),
    p_fmt = fmt_p(p.value)
  )

# Write tidy CSV
write_csv(digest, file.path(stats_dir, "results_digest.csv"))

# Write a readable TXT + print to console
txt_path <- file.path(logs_dir, "results_digest.txt")
sink(txt_path)

cat("SIBling schizophrenia case study — RESULTS DIGEST\n")
cat("Generated:", format(Sys.time()), "\n\n")

cat("=== RQ1: Salience trend ===\n")
print(digest %>%
        filter(section == "RQ1 salience trend") %>%
        select(form, metric, term, estimate_fmt, se_fmt, p_fmt, note))
cat("\n")

cat("=== RQ2–RQ4: Dimension trends (Stage 1) ===\n")
print(digest %>%
        filter(section == "RQ2–RQ4 dimension trends") %>%
        select(form, metric, term, estimate_fmt, se_fmt, p_fmt, note) %>%
        arrange(metric, form))
cat("\n")

cat("=== Stage 2: Dimension trends controlling for salience ===\n")
print(digest %>%
        filter(section == "Stage 2 trends + salience covariate") %>%
        select(form, metric, term, estimate_fmt, se_fmt, p_fmt, note) %>%
        arrange(metric, form, term))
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
cat("\n")

cat("=== Supplement: noun vs adjective (Year × Form interaction) ===\n")
if (nrow(comp_int) == 0) {
  cat("No interaction term matched 'year_dec:form'. Check supp_form_comparison.csv term names.\n")
} else {
  print(digest %>%
          filter(section == "Supplement: noun vs adjective (Year × Form)",
                 str_detect(term, "year_dec:form")) %>%
          select(metric, term, estimate_fmt, se_fmt, p_fmt, note))
}
cat("\n\nWrote:\n")
cat(" -", file.path(stats_dir, "results_digest.csv"), "\n")
cat(" -", txt_path, "\n")

sink()

# Console ping
cat("Done.\n")
cat("See:\n")
cat("  -", file.path(stats_dir, "results_digest.csv"), "\n")
cat("  -", txt_path, "\n")