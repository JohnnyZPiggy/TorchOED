remotes::install_version("ICAOD", version="1.0.2", upgrade="never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
library(ICAOD)
out <- Sys.getenv("R_ORACLE_OUT")
res <- list(locally_args = names(formals(ICAOD::locally)))
loc <- function(K) tryCatch({
  setTimeLimit(elapsed = 600, transient = TRUE)
  fit <- locally(formula = ~ V * x / (K + x), predvars = "x", parvars = c("V", "K"),
    lx = 0, ux = 1, inipars = c(1, K), k = 2, iter = 200, ICA.control = list(rseed = 1, checkfreq = Inf))
  e <- fit$evol[[length(fit$evol)]]
  list(status = "PASS", K = K, x = e$x, weights = e$w, min_cost = e$min_cost)
}, error = function(e) list(status = "NOT_RUN", K = K, error = conditionMessage(e)))
res$locally <- lapply(c(0.5, 2), loc)
setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
ok <- all(vapply(res$locally, function(r) r$status == "PASS", logical(1)))
res$minimax <- if (!ok) list(status = "NOT_RUN", error = "locally did not return both designs") else tryCatch({
  setTimeLimit(elapsed = 1200, transient = TRUE)
  tab <- res$locally
  LD <- function(V, K) { r <- tab[[which.min(abs(c(0.5, 2) - K))]]; list(x = r$x, w = r$weights) }
  fit <- minimax(formula = ~ V * x / (K + x), predvars = "x", parvars = c("V", "K"),
    lx = 0, ux = 1, lp = c(1, 0.5), up = c(1, 2), n.grid = 2, x = c(0.1, 0.25, 0.4, 0.5, 0.75, 1), k = 6,
    iter = 200, standardized = TRUE, localdes = LD, ICA.control = list(rseed = 1, checkfreq = Inf))
  e <- fit$evol[[length(fit$evol)]]
  list(status = "PASS", x = e$x, weights = e$w, min_cost = e$min_cost, iterations = length(fit$evol))
}, error = function(e) list(status = "NOT_RUN", error = conditionMessage(e)))
setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
jsonlite::write_json(res, file.path(out, "probe.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE, force = TRUE)
capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
