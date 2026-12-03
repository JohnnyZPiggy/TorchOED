remotes::install_version("ICAOD", version="1.0.2", upgrade="never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
library(ICAOD)
out <- Sys.getenv("R_ORACLE_OUT")
xs <- c(0.1, 0.25, 0.4, 0.5, 0.75, 1)
LD <- function(V, K) list(x = c(K / (2 * K + 1), 1), w = c(0.5, 0.5))
ans <- tryCatch({
  setTimeLimit(elapsed = 1200, transient = TRUE)
  fit <- minimax(formula = ~ V * x / (K + x), predvars = "x", parvars = c("V", "K"),
    lx = 0, ux = 1, lp = c(1, 0.5), up = c(1, 2), n.grid = 2, x = xs, k = length(xs),
    iter = 200, standardized = TRUE, localdes = LD, ICA.control = list(rseed = 1, checkfreq = Inf))
  capture.output(str(fit, max.level = 2), file = file.path(out, "fit_str.txt"))
  e <- fit$evol[[length(fit$evol)]]
  list(status = "PASS", x = e$x, weights = e$w, min_cost = e$min_cost, evol_fields = names(e),
    iterations = length(fit$evol),
    call = "minimax MM standardized D; x = (0.1,0.25,0.4,0.5,0.75,1) fixed; V = 1, K in {0.5, 2} (n.grid = 2); iter 200; rseed 1")
}, error = function(e) list(status = "NOT_RUN", error = conditionMessage(e)))
setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
jsonlite::write_json(ans, file.path(out, "r.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE, force = TRUE)
capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
