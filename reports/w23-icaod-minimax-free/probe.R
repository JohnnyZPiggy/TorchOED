remotes::install_version("ICAOD", version="1.0.2", upgrade="never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
library(ICAOD)
out <- Sys.getenv("R_ORACLE_OUT")
LD <- function(V, K) list(x = c(K / (2 * K + 1), 1), w = c(0.5, 0.5))
run <- function(k) tryCatch({
  setTimeLimit(elapsed = 480, transient = TRUE)
  fit <- minimax(formula = ~ V * x / (K + x), predvars = "x", parvars = c("V", "K"),
    lx = 0, ux = 1, lp = c(1, 0.5), up = c(1, 2), n.grid = 2, k = k,
    iter = 200, standardized = TRUE, localdes = LD, ICA.control = list(rseed = 1, checkfreq = Inf))
  e <- fit$evol[[length(fit$evol)]]
  list(status = "PASS", k = k, x = e$x, weights = e$w, min_cost = e$min_cost, iterations = length(fit$evol))
}, error = function(e) list(status = "NOT_RUN", k = k, error = conditionMessage(e)))
res <- list(minimax_args = names(formals(ICAOD::minimax)))
res$free <- lapply(c(2, 3), run)
setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
jsonlite::write_json(res, file.path(out, "probe.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE, force = TRUE)
capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
