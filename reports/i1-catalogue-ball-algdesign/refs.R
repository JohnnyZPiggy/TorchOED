remotes::install_version("AlgDesign", version = "1.2.1.2", upgrade = "never")
stopifnot(packageVersion("AlgDesign") == package_version("1.2.1.2"))
library(AlgDesign)

out <- Sys.getenv("R_ORACLE_OUT")
entries <- jsonlite::fromJSON("reports/i1-catalogue-ball/catalogue.json", simplifyDataFrame = FALSE)$entries

build_cand <- function(family, k) {
  if (family == "ball-grid5") {
    G <- as.matrix(expand.grid(rep(list(c(-1, -0.5, 0, 0.5, 1)), k)))
    X <- G[rowSums(G^2) <= 1 + 1e-12, , drop = FALSE]
  } else if (family == "cube-grid3") {
    X <- as.matrix(expand.grid(rep(list(c(-1, 0, 1)), k)))
  } else {
    G <- as.matrix(expand.grid(rep(list(0:4), k)))
    X <- G[rowSums(G) == 4, , drop = FALSE] / 4
  }
  df <- as.data.frame(unname(X))
  names(df) <- paste0("x", seq_len(k))
  df
}

formula_for <- function(family, model) {
  if (family == "ball-grid5" || family == "cube-grid3") {
    if (model == "linear") "~ ." else if (model == "interaction") "~ .^2" else "~ quad(.)"
  } else {
    if (model == "linear") "~ -1 + ." else "~ -1 + .^2"
  }
}

cache <- new.env(parent = emptyenv())
results <- list()
for (e in entries) {
  key <- paste(e$family, e$k, sep = ":")
  if (!exists(key, envir = cache, inherits = FALSE)) {
    assign(key, build_cand(e$family, e$k), envir = cache)
  }
  cand <- get(key, envir = cache, inherits = FALSE)
  fstr <- formula_for(e$family, e$model)
  frml <- as.formula(fstr)
  crit <- e$criterion
  call_str <- sprintf('optFederov(%s, data = cand, approximate = TRUE, criterion = "%s", nRepeats = 1)', fstr, crit)
  mm_frml <- if (fstr == "~ quad(.)") expand.formula(frml, colnames(cand)) else frml
  p_col <- ncol(model.matrix(mm_frml, data = cand))
  results[[e$id]] <- tryCatch({
    set.seed(1)
    t0 <- system.time(res <- optFederov(frml, data = cand, approximate = TRUE, criterion = crit, nRepeats = 1))
    w <- res$design$Rep
    if (is.null(w)) w <- res$design$Proportions
    if (is.null(w)) w <- res$design$Proportion
    rec <- list(
      status = "OK",
      m = nrow(cand),
      p = p_col,
      points = unname(as.matrix(cand[res$rows, , drop = FALSE])),
      weights = as.numeric(w) / sum(as.numeric(w)),
      elapsed = as.numeric(t0[["elapsed"]]),
      call = call_str
    )
    for (nm in c("D", "A", "I")) {
      if (!is.null(res[[nm]])) rec[[nm]] <- as.numeric(res[[nm]])
    }
    rec
  }, error = function(err) {
    list(status = "R_ERROR", m = nrow(cand), p = p_col, error = conditionMessage(err), call = call_str)
  })
}
jsonlite::write_json(results, file.path(out, "r.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
