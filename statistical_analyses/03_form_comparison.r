suppressPackageStartupMessages({
  library(tidyverse)
  library(nlme)
})

# ------------------------------------------------------------
# Output dirs
# ------------------------------------------------------------
dir.create("statistical_analyses/output/stats", recursive = TRUE, showWarnings = FALSE)
dir.create("statistical_analyses/output/logs",  recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# Input panel
# ------------------------------------------------------------
panel_path <- "statistical_analyses/output/stats/yearly_panel_stacked.csv"
if (!file.exists(panel_path)) {
  stop(
    "Panel not found at: ", panel_path,
    "\nYou *did* write it earlier, so this usually means 03_form_comparison.r is still pointing to output/stats/...",
    "\nOverwrite this script with the version I gave you."
  )
}
df <- read_csv(panel_path, show_col_types = FALSE)

# Safety: required columns
need_cols <- c("form", "year", "log_salience", "valence", "valence_se", "arousal", "arousal_se", "breadth", "breadth_se")
missing_cols <- setdiff(need_cols, names(df))
if (length(missing_cols) > 0) {
  stop("Panel is missing required columns: ", paste(missing_cols, collapse = ", "))
}

# Create centred year in single-year units
year0 <- min(df$year, na.rm = TRUE)
df <- df %>%
  mutate(year_c = year - year0)

# ------------------------------------------------------------
# Targets
# ------------------------------------------------------------
targets <- tribble(
  ~metric,        ~se_col,
  "log_salience", NA_character_,
  "valence",      "valence_se",
  "arousal",      "arousal_se",
  "breadth",      "breadth_se"
)

# ------------------------------------------------------------
# Helper: tidy nlme::gls using summary(m)$tTable (no broom)
# ------------------------------------------------------------
tidy_gls <- function(m) {
  tt <- summary(m)$tTable

  cn <- colnames(tt)

  est_col <- if ("Value" %in% cn) "Value" else cn[1]
  se_col  <- if ("Std.Error" %in% cn) "Std.Error" else cn[2]

  t_col <- c("t-value", "t.value", "t", "T-value", "T.Value")
  t_col <- t_col[t_col %in% cn][1]
  if (is.na(t_col)) t_col <- cn[min(3, length(cn))]

  p_col <- c("p-value", "p.value", "p", "P(>|t|)")
  p_col <- p_col[p_col %in% cn][1]
  if (is.na(p_col)) p_col <- cn[min(4, length(cn))]

  tibble(
    term      = rownames(tt),
    estimate  = as.numeric(tt[, est_col]),
    std.error = as.numeric(tt[, se_col]),
    statistic = as.numeric(tt[, t_col]),
    p.value   = as.numeric(tt[, p_col])
  )
}

get_ar1_phi <- function(model) {
  cs <- model$modelStruct$corStruct
  if (is.null(cs)) return(NA_real_)
  as.numeric(coef(cs, unconstrained = FALSE))
}

# ------------------------------------------------------------
# Fit
# ------------------------------------------------------------
fit_compare <- function(metric, se_col) {
  f <- as.formula(paste0(metric, " ~ year_c * form"))

  w <- NULL
  if (!is.na(se_col) && se_col %in% names(df)) {
    # varFixed expects a variance, so use SE^2
    w <- varFixed(as.formula(paste0("~ I(", se_col, "^2)")))
  }

  gls(
    f,
    data = df,
    correlation = corAR1(form = ~ year | form),
    weights = w,
    method = "REML",
    na.action = na.omit
  )
}

# ------------------------------------------------------------
# Run + write
# ------------------------------------------------------------
out <- map_dfr(seq_len(nrow(targets)), function(i) {
  metric <- targets$metric[i]
  secol  <- targets$se_col[i]

  m <- fit_compare(metric, secol)
  phi <- get_ar1_phi(m)

  tidy_gls(m) %>%
    mutate(
      metric = metric,
      se_col = secol,
      model = "year_c_by_form_AR1",
      phi_ar1 = phi
    )
})

out_path <- "statistical_analyses/output/stats/supp_form_comparison.csv"
write_csv(out, out_path)
cat("Wrote ", out_path, "\n", sep = "")

# Log
sink("statistical_analyses/output/logs/03_form_comparison_runlog.txt")
cat("=== 03_form_comparison ===\n\n")
cat("Panel: ", panel_path, "\n", sep = "")
cat("Rows: ", nrow(df), "\n", sep = "")
cat("Centered year at: ", year0, "\n\n", sep = "")
cat("Targets:\n")
print(targets)
cat("\nPreview:\n")
print(out %>% select(metric, term, estimate, std.error, statistic, p.value, phi_ar1) %>% head(12))
sink()