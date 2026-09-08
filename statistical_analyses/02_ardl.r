suppressPackageStartupMessages({
  library(tidyverse)
  library(zoo)
  library(dynlm)
  library(tseries)
  library(lmtest)
  library(sandwich)
  library(strucchange)
})

# ------------------------------------------------------------
# Paths / dirs
# ------------------------------------------------------------
dir.create("statistical_analyses/output/logs",  recursive = TRUE, showWarnings = FALSE)
dir.create("statistical_analyses/output/stats", recursive = TRUE, showWarnings = FALSE)

panel_path <- "statistical_analyses/output/stats/yearly_panel_stacked.csv"
if (!file.exists(panel_path)) {
  stop("Panel not found at: ", panel_path, "\nRun statistical_analyses/00_build_panel.r first.")
}
df <- read_csv(panel_path, show_col_types = FALSE)

metrics <- c("valence", "arousal", "breadth")

# ------------------------------------------------------------
# ADF helper (LOG ONLY; does not control transformation)
# ------------------------------------------------------------
adf_pval <- function(x){
  x <- as.numeric(x)
  x <- x[is.finite(x)]
  tryCatch(adf.test(x)$p.value, error = function(e) NA_real_)
}

fit_ardl_one <- function(data_form, metric){

  d <- data_form %>%
    select(year, all_of(metric), log_salience) %>%
    drop_na() %>%
    mutate(
      year = as.integer(year),
      !!metric := as.numeric(.data[[metric]]),
      log_salience = as.numeric(log_salience)
    ) %>%
    arrange(year)

  # Guard: need some data
  if (nrow(d) < 12) {
    return(list(
      results = tibble(
        term = NA_character_, estimate = NA_real_, se_hac = NA_real_, t = NA_real_, p = NA_real_,
        p_lag = NA_integer_, q_lag = NA_integer_, AIC = NA_real_,
        y_transform = NA_character_, x_transform = NA_character_,
        y_adf_p = NA_real_, x_adf_p = NA_real_,
        note = "Too few observations before modeling"
      ),
      diagnostics = tibble(
        bg_p = NA_real_, bp_p = NA_real_, cusum_p = NA_real_,
        p_lag = NA_integer_, q_lag = NA_integer_, AIC = NA_real_,
        y_transform = NA_character_, x_transform = NA_character_,
        y_adf_p = NA_real_, x_adf_p = NA_real_,
        note = "Too few observations before modeling"
      )
    ))
  }

  # zoo indexed by year as Date (for dynlm lags)
  z0 <- zoo(
    d[, c(metric, "log_salience")],
    order.by = as.Date(paste0(d$year, "-01-01"))
  )

  # Record ADF p-values (for reporting only)
  y_adf_p <- adf_pval(coredata(z0[, metric]))
  x_adf_p <- adf_pval(coredata(z0[, "log_salience"]))

  # ------------------------------------------------------------
  # FORCE DIFFERENCING (diff/diff) for clean "Δx leads Δy" interpretation
  # ------------------------------------------------------------
  y_z <- diff(z0[, metric, drop = FALSE])
  x_z <- diff(z0[, "log_salience", drop = FALSE])

  z <- na.omit(merge(y_z, x_z))
  colnames(z) <- c(metric, "log_salience")

  # Guard: enough rows after differencing + lags
  if (NROW(z) < 12) {
    return(list(
      results = tibble(
        term = NA_character_, estimate = NA_real_, se_hac = NA_real_, t = NA_real_, p = NA_real_,
        p_lag = NA_integer_, q_lag = NA_integer_, AIC = NA_real_,
        y_transform = "diff", x_transform = "diff",
        y_adf_p = y_adf_p, x_adf_p = x_adf_p,
        note = "Too few observations after differencing/alignment"
      ),
      diagnostics = tibble(
        bg_p = NA_real_, bp_p = NA_real_, cusum_p = NA_real_,
        p_lag = NA_integer_, q_lag = NA_integer_, AIC = NA_real_,
        y_transform = "diff", x_transform = "diff",
        y_adf_p = y_adf_p, x_adf_p = x_adf_p,
        note = "Too few observations after differencing/alignment"
      )
    ))
  }

  # ------------------------------------------------------------
  # Lag search grid (annual data: small)
  # ------------------------------------------------------------
  safe_dynlm <- function(p, q){
    fml <- as.formula(
      paste0(metric, " ~ L(", metric, ",1:", p, ") + L(log_salience,1:", q, ")")
    )
    tryCatch(dynlm(fml, data = z), error = function(e) NULL)
  }

  grid <- expand_grid(p = 1:2, q = 1:2) %>%
    mutate(
      model = map2(p, q, safe_dynlm),
      AIC = map_dbl(model, ~ if (is.null(.x)) Inf else AIC(.x))
    ) %>%
    arrange(AIC)

  grid_ok <- grid %>% filter(is.finite(AIC))
  if (nrow(grid_ok) == 0) {
    return(list(
      results = tibble(
        term = NA_character_, estimate = NA_real_, se_hac = NA_real_, t = NA_real_, p = NA_real_,
        p_lag = NA_integer_, q_lag = NA_integer_, AIC = NA_real_,
        y_transform = "diff", x_transform = "diff",
        y_adf_p = y_adf_p, x_adf_p = x_adf_p,
        note = "All dynlm models failed in lag grid"
      ),
      diagnostics = tibble(
        bg_p = NA_real_, bp_p = NA_real_, cusum_p = NA_real_,
        p_lag = NA_integer_, q_lag = NA_integer_, AIC = NA_real_,
        y_transform = "diff", x_transform = "diff",
        y_adf_p = y_adf_p, x_adf_p = x_adf_p,
        note = "All dynlm models failed in lag grid"
      )
    ))
  }

  best <- grid_ok %>% slice(1)
  m <- best$model[[1]]

  # ------------------------------------------------------------
  # HAC inference: use a lag tied to selected (p,q)
  # ------------------------------------------------------------
  nw_lag <- max(1, best$p, best$q)

  hac <- tryCatch(
    coeftest(m, vcov = NeweyWest(m, lag = nw_lag, prewhite = FALSE)),
    error = function(e) NULL
  )

  if (is.null(hac)) {
    return(list(
      results = tibble(
        term = NA_character_, estimate = NA_real_, se_hac = NA_real_, t = NA_real_, p = NA_real_,
        p_lag = best$p, q_lag = best$q, AIC = best$AIC,
        y_transform = "diff", x_transform = "diff",
        y_adf_p = y_adf_p, x_adf_p = x_adf_p,
        note = "HAC/coeftest failed"
      ),
      diagnostics = tibble(
        bg_p = NA_real_, bp_p = NA_real_, cusum_p = NA_real_,
        p_lag = best$p, q_lag = best$q, AIC = best$AIC,
        y_transform = "diff", x_transform = "diff",
        y_adf_p = y_adf_p, x_adf_p = x_adf_p,
        note = "HAC/coeftest failed"
      )
    ))
  }

  # ------------------------------------------------------------
  # Diagnostics (BG order based on model size)
  # ------------------------------------------------------------
  bg_order <- max(1, best$p + best$q)

  bg_p <- tryCatch(bgtest(m, order = bg_order)$p.value, error = function(e) NA_real_)
  bp_p <- tryCatch(bptest(m)$p.value, error = function(e) NA_real_)
  cusum_p <- tryCatch({
    ef <- efp(formula(m), data = z, type = "Rec-CUSUM")
    sctest(ef)$p.value
  }, error = function(e) NA_real_)

  hac_df <- tibble(
    term = rownames(hac),
    estimate = hac[, 1],
    se_hac = hac[, 2],
    t = hac[, 3],
    p = hac[, 4]
  )

  list(
    results = hac_df %>%
      mutate(
        p_lag = best$p,
        q_lag = best$q,
        AIC = best$AIC,
        y_transform = "diff",
        x_transform = "diff",
        y_adf_p = y_adf_p,
        x_adf_p = x_adf_p,
        note = NA_character_
      ),
    diagnostics = tibble(
      bg_p = bg_p,
      bp_p = bp_p,
      cusum_p = cusum_p,
      p_lag = best$p,
      q_lag = best$q,
      AIC = best$AIC,
      y_transform = "diff",
      x_transform = "diff",
      y_adf_p = y_adf_p,
      x_adf_p = x_adf_p,
      note = NA_character_
    )
  )
}

all_results <- list()
all_diags <- list()

for (f in unique(df$form)){
  df_f <- df %>% filter(form == f)
  for (m in metrics){
    out <- fit_ardl_one(df_f, m)
    all_results[[paste(f, m, sep="__")]] <- out$results %>% mutate(form = f, metric = m)
    all_diags[[paste(f, m, sep="__")]] <- out$diagnostics %>% mutate(form = f, metric = m)
  }
}

res  <- bind_rows(all_results)
diag <- bind_rows(all_diags)

write_csv(res,  "statistical_analyses/output/stats/rq6_ardl_results.csv")
write_csv(diag, "statistical_analyses/output/stats/rq6_ardl_diagnostics.csv")

# lightweight log for sanity
sink("statistical_analyses/output/logs/02_ardl_runlog.txt")
cat("ARDL run completed.\n\n")
cat("Panel:", panel_path, "\n\n")
cat("Diagnostics preview:\n")
print(diag %>% select(form, metric, p_lag, q_lag, AIC, y_transform, x_transform, y_adf_p, x_adf_p, bg_p, bp_p, cusum_p, note))
sink()

cat("Wrote ARDL outputs to statistical_analyses/output/stats/ and log to statistical_analyses/output/logs/\n")