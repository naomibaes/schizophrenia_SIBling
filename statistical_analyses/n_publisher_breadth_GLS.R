# Run locally from the project root or select the aggregate TDM export.
library(nlme)
run_breadth <- function(path) {
  x <- read.csv(path, stringsAsFactors=FALSE)
  stopifnot(nrow(x)==160L, !anyNA(x), all(x$year %in% 1985:2024),
            all(x$target %in% c("schizophrenia","schizophrenic")),
            all(x$condition %in% c("baseline","panel7")),
            !anyDuplicated(x[c("target","year","condition")]),
            all(x$n_total>=50), all(x$breadth_se>0), max(x$baseline_error)<=1e-7)
  results <- coefs <- list()
  for (term in unique(x$target)) for (cond in c("baseline","panel7")) {
    d <- subset(x, target==term & condition==cond)
    d <- d[order(d$year),]
    d$yc <- d$year-1985
    fit <- function(f,method) gls(f,data=d,correlation=corAR1(form=~year),
        weights=varFixed(~I(breadth_se^2)),method=method,na.action=na.fail)
    lin <- breadth ~ yc
    quad <- breadth ~ yc + I(yc^2)
    m1 <- fit(lin,"ML")
    m2 <- fit(quad,"ML")
    cmp <- anova(m1,m2)
    p <- cmp[["p-value"]][2]
    r1 <- fit(lin,"REML")
    r2 <- fit(quad,"REML")
    b <- coef(r2)
    vertex <- unname(1985-b[2]/(2*b[3]))
    l <- summary(r1)$tTable[2,]
    if (cond=="baseline") {
      expected <- if (term=="schizophrenia") 0.0004161 else 0.0003529
      if(abs(l[1]-expected)>1e-6) stop("Check 1985-2024 baseline slope for ",term)
    }
    results[[length(results)+1L]] <- data.frame(target=term,condition=cond,
      min_pool=min(d$n_total),linear_b=l[1],linear_se=l[2],linear_p=l[length(l)],
      quadratic_b=b[3],delta_AIC=AIC(m2)-AIC(m1),LRT=cmp[["L.Ratio"]][2],
      LRT_p=p,vertex=if(p<.05 && is.finite(vertex) && vertex>=1985 && vertex<=2024) vertex else NA_real_,
      row.names=NULL)
    for (spec in c("linear","quadratic")) {
      mod <- if(spec=="linear") r1 else r2
      tab <- summary(mod)$tTable
      ci <- qt(.975,nrow(d)-nrow(tab))*tab[,2]
      coefs[[length(coefs)+1L]] <- data.frame(target=term,condition=cond,model=spec,
        term=rownames(tab),estimate=tab[,1],se=tab[,2],lower95=tab[,1]-ci,
        upper95=tab[,1]+ci,p=tab[,ncol(tab)],phi=as.numeric(coef(mod$modelStruct$corStruct,
        unconstrained=FALSE)),row.names=NULL)
    }
  }
  out <- do.call(rbind,results)
  write.csv(out,file.path(dirname(path),"breadth_model_comparisons.csv"),row.names=FALSE)
  write.csv(do.call(rbind,coefs),file.path(dirname(path),"breadth_GLS_coefficients.csv"),row.names=FALSE)
  print(out,digits=5,row.names=FALSE)
  message("Both conditions cover 1985-2024. Negative delta AIC favours curvature. LRT_p tests added curvature.")
  message("Saved in ",dirname(path))
}
path <- "output/robustness_publisher/publisher_breadth_1985_2024.csv"
run_breadth(if(file.exists(path)) path else file.choose())
