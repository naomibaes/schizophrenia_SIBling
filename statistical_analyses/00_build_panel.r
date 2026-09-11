suppressPackageStartupMessages({
  library(tidyverse)
})

# ------------------------------------------------------------
# Output dirs
# ------------------------------------------------------------
dir.create("statistical_analyses/output/stats", recursive = TRUE, showWarnings = FALSE)
dir.create("statistical_analyses/output/logs",  recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# CONFIG
#
# PRIMARY Breadth estimator:
# - 50 sentences per draw
# - 10 draws per form/year
# - without replacement within each draw
# - complete annual pool restored before next draw
# - annual Breadth = mean of the 10 draw-level scores
# - annual SE = SD across the 10 scores / sqrt(10)
# - 95% t interval with df = 9
# ------------------------------------------------------------
cfg <- tribble(
  ~form,            ~salience_file,                                                               ~breadth_file,                                                                  ~valence_file,                                               ~arousal_file,
  "schizophrenia",  "output/indices_complementary/rel_freq_text_counts_byyear_schizophrenia.csv", "output/SIB_trends/breadth_scores_schizophrenia_yearly_n50_rep10_1985_2025.csv", "output/SIB_trends/schizophrenia_annual_valence_indices.csv", "output/SIB_trends/schizophrenia_annual_arousal_indices.csv",
  "schizophrenic",  "output/indices_complementary/rel_freq_text_counts_byyear_schizophrenic.csv", "output/SIB_trends/breadth_scores_schizophrenic_yearly_n50_rep10_1985_2025.csv", "output/SIB_trends/schizophrenic_annual_valence_indices.csv", "output/SIB_trends/schizophrenic_annual_arousal_indices.csv"
)

YEAR_MIN <- 1985
YEAR_MAX <- 2025

# ------------------------------------------------------------
# Fail fast if any input file is missing
# ------------------------------------------------------------
missing <- cfg %>%
  pivot_longer(cols = ends_with("_file"), names_to = "which", values_to = "path") %>%
  mutate(exists = file.exists(path)) %>%
  filter(!exists)

if (nrow(missing) > 0) {
  cat("\nMissing required input files:\n")
  print(missing %>% select(form, which, path))
  stop("One or more required input files were not found. Fix cfg paths and re-run.")
}

# ------------------------------------------------------------
# Read + validate primary Breadth file
# ------------------------------------------------------------
read_primary_breadth <- function(path) {
  b <- read_csv(path, show_col_types = FALSE)

  required <- c(
    "year",
    "n_total",
    "n_used_per_draw",
    "n_reps",
    "breadth_score",
    "breadth_rep_sd",
    "breadth_rep_se",
    "ci_level",
    "degrees_freedom",
    "t_critical",
    "breadth_ci_lo",
    "breadth_ci_hi"
  )

  missing_cols <- setdiff(required, names(b))
  if (length(missing_cols) > 0) {
    stop(
      "Primary Breadth file ", path,
      " is missing required columns: ",
      paste(missing_cols, collapse = ", "),
      call. = FALSE
    )
  }

  bad <- b %>%
    filter(
      n_used_per_draw != 50 |
      n_reps != 10 |
      degrees_freedom != 9
    )

  if (nrow(bad) > 0) {
    cat("\nUnexpected Breadth sampling metadata in:\n", path, "\n")
    print(bad %>% select(year, n_used_per_draw, n_reps, degrees_freedom))
    stop("Primary Breadth file does not match the intended 50 x 10 estimator.")
  }

  b %>%
    transmute(
      year,
      breadth = breadth_score,
      breadth_se = breadth_rep_se,
      breadth_rep_sd,
      breadth_ci_lo,
      breadth_ci_hi,
      breadth_ci_level = ci_level,
      breadth_df = degrees_freedom,
      breadth_t_critical = t_critical,
      breadth_n_total = n_total,
      breadth_n_used_per_draw = n_used_per_draw,
      breadth_n_reps = n_reps
    )
}

# ------------------------------------------------------------
# Read + build yearly panel per form
# ------------------------------------------------------------
read_panel <- function(form, salience_file, breadth_file, valence_file, arousal_file) {

  sal <- read_csv(salience_file, show_col_types = FALSE) %>%
    transmute(
      year,
      salience = proportion,
      log_salience = log(proportion + 1e-12)
    )

  breadth <- read_primary_breadth(breadth_file)

  val <- read_csv(valence_file, show_col_types = FALSE) %>%
    transmute(
      year,
      valence = avg_valence_index,
      valence_se = se_valence_index
    )

  aro <- read_csv(arousal_file, show_col_types = FALSE) %>%
    transmute(
      year,
      arousal = avg_arousal_index,
      arousal_se = se_arousal_index
    )

  sal %>%
    left_join(breadth, by = "year") %>%
    left_join(val,     by = "year") %>%
    left_join(aro,     by = "year") %>%
    mutate(form = form) %>%
    arrange(year)
}

df <- pmap_dfr(cfg, read_panel) %>%
  filter(year >= YEAR_MIN, year <= YEAR_MAX) %>%
  group_by(form) %>%
  mutate(
    year0 = min(year, na.rm = TRUE),
    year_c = year - year0
  ) %>%
  ungroup()

if (nrow(df) == 0) {
  stop("After filtering to ", YEAR_MIN, "–", YEAR_MAX,
       ", panel has 0 rows. Check input year columns.")
}

# ------------------------------------------------------------
# Primary Breadth sanity checks
# ------------------------------------------------------------
bad_breadth <- df %>%
  filter(
    is.na(breadth) |
    is.na(breadth_se) |
    !is.finite(breadth_se) |
    breadth_se <= 0
  )

if (nrow(bad_breadth) > 0) {
  cat("\nInvalid primary Breadth values:\n")
  print(bad_breadth %>% select(form, year, breadth, breadth_se))
  stop("Primary Breadth panel failed sanity checks.")
}

# ------------------------------------------------------------
# Yearly-series descriptives
# ------------------------------------------------------------
series_specs <- tribble(
  ~metric,        ~value_col,      ~se_col,
  "log_salience", "log_salience",  NA_character_,
  "valence",      "valence",       "valence_se",
  "arousal",      "arousal",       "arousal_se",
  "breadth",      "breadth",       "breadth_se"
)

compute_series_descriptives <- function(data, value_col, se_col = NA_character_) {

  if (is.na(se_col) || !(se_col %in% names(data))) {
    d <- data %>%
      select(year, all_of(value_col)) %>%
      drop_na(all_of(value_col)) %>%
      arrange(year)
  } else {
    d <- data %>%
      select(year, all_of(value_col), all_of(se_col)) %>%
      drop_na(all_of(value_col)) %>%
      arrange(year)
  }

  out <- tibble(
    n_points    = nrow(d),
    year_min    = min(d$year, na.rm = TRUE),
    year_max    = max(d$year, na.rm = TRUE),
    mean        = mean(d[[value_col]], na.rm = TRUE),
    sd          = sd(d[[value_col]], na.rm = TRUE),
    median      = median(d[[value_col]], na.rm = TRUE),
    min         = min(d[[value_col]], na.rm = TRUE),
    max         = max(d[[value_col]], na.rm = TRUE),
    start_value = d[[value_col]][1],
    end_value   = d[[value_col]][nrow(d)],
    net_change  = d[[value_col]][nrow(d)] - d[[value_col]][1]
  )

  if (!is.na(se_col) && se_col %in% names(d)) {
    se_vals <- d[[se_col]]
    out <- out %>%
      mutate(
        mean_se = mean(se_vals, na.rm = TRUE),
        se_min  = min(se_vals, na.rm = TRUE),
        se_max  = max(se_vals, na.rm = TRUE)
      )
  } else {
    out <- out %>%
      mutate(
        mean_se = NA_real_,
        se_min  = NA_real_,
        se_max  = NA_real_
      )
  }

  out
}

descriptives <- df %>%
  group_by(form) %>%
  group_modify(~{
    map_dfr(seq_len(nrow(series_specs)), function(i) {
      metric    <- series_specs$metric[i]
      value_col <- series_specs$value_col[i]
      se_col    <- series_specs$se_col[i]

      compute_series_descriptives(.x, value_col = value_col, se_col = se_col) %>%
        mutate(metric = metric, .before = 1)
    })
  }) %>%
  ungroup() %>%
  select(
    form, metric, n_points, year_min, year_max,
    mean, sd, median, min, max, start_value, end_value, net_change,
    mean_se, se_min, se_max
  )

desc_csv <- "statistical_analyses/output/stats/yearly_series_descriptives.csv"
write_csv(descriptives, desc_csv)
cat("Wrote ", desc_csv, "\n", sep = "")

# ------------------------------------------------------------
# Write primary panel + sanity log
# ------------------------------------------------------------
out_csv <- "statistical_analyses/output/stats/yearly_panel_stacked.csv"
write_csv(df, out_csv)
cat("Wrote ", out_csv, "\n", sep = "")

sink("statistical_analyses/output/logs/00_build_panel_sanity.txt")
cat("=== 00_build_panel sanity ===\n\n")
cat("Window:", YEAR_MIN, "to", YEAR_MAX, "\n")
cat("PRIMARY Breadth: 50 sentences x 10 draws per form/year\n")
cat("Breadth point estimate: mean of 10 draw-level scores\n")
cat("Breadth SE: SD across 10 scores / sqrt(10)\n")
cat("Breadth interval: 95% t interval, df = 9\n\n")

cat("Rows total:", nrow(df), "\n")
cat("\nRows per form:\n")
print(table(df$form))

cat("\nYear range by form:\n")
print(
  df %>%
    group_by(form) %>%
    summarise(
      min_year = min(year, na.rm = TRUE),
      max_year = max(year, na.rm = TRUE),
      n = n(),
      .groups = "drop"
    )
)

cat("\nNA counts by column:\n")
print(colSums(is.na(df)))

cat("\nBreadth estimator metadata:\n")
print(
  df %>%
    group_by(form) %>%
    summarise(
      n_used_per_draw = unique(breadth_n_used_per_draw),
      n_reps = unique(breadth_n_reps),
      df = unique(breadth_df),
      ci_level = unique(breadth_ci_level),
      min_annual_pool = min(breadth_n_total),
      max_annual_pool = max(breadth_n_total),
      .groups = "drop"
    )
)

cat("\nYearly series descriptives:\n")
print(descriptives)
sink()
