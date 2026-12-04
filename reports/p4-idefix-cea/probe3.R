library(idefix)
out <- Sys.getenv("R_ORACLE_OUT")
set.seed(123)
mu <- c(1.2, 0.8, 0.2, -0.3, -1.2, 1.6, 2.2)
pd <- MASS::mvrnorm(n = 10, mu = mu, Sigma = diag(length(mu)))
draws <- list(matrix(pd[, 1], ncol = 1), pd[, 2:7])
res <- tryCatch({
  d <- CEA(lvls = c(3, 3, 3), coding = c("D", "D", "D"), par.draws = draws, alt.cte = c(0, 1),
           n.alts = 2, n.sets = 8, parallel = FALSE)
  best <- if (is.null(d$BestDesign)) d else d$BestDesign
  list(status = if (is.null(best$design)) "NOT_RUN" else "PASS",
       names_result = names(d), names_best = names(best),
       design = unname(best$design), rows = rownames(best$design), cols = colnames(best$design),
       db_error = best$DB.error, inf_error = best$inf.error)
}, error = function(e) list(status = "NOT_RUN", error = conditionMessage(e)))
res <- c(list(idefix = as.character(packageVersion("idefix")), draws = unname(pd)), res)
jsonlite::write_json(res, file.path(out, "cea.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
