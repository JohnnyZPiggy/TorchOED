remotes::install_version("ICAOD", version = "1.0.2", upgrade = "never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
library(ICAOD)
library(jsonlite)

out <- Sys.getenv("R_ORACLE_OUT", unset = ".")
LD <- function(V, K) list(x = c(K / (2 * K + 1), 1), w = c(0.5, 0.5))

# Step 1 verification: evaluate ICAOD's own standardized efficiency of the local optimum at K = 0.5 and K = 5
check_local <- tryCatch({
  funcs <- ICAOD:::check_common_args(
    fimfunc = NULL,
    formula = ~ V * x / (K + x),
    predvars = "x",
    parvars = c("V", "K"),
    family = gaussian(),
    lx = 0, ux = 1, iter = 1, k = 2,
    paramvectorized = FALSE,
    prior = list(), x = NULL, user_crtfunc = NULL, user_sensfunc = NULL
  )
  fim_fn <- funcs$fimfunc_formula
  out_chk <- list()
  for (K0 in c(0.5, 5.0)) {
    des <- LD(1.0, K0)
    M_loc <- fim_fn(x = des$x, w = des$w, param = c(1.0, K0))
    det_loc <- det(M_loc)
    eff <- (det_loc / det_loc)^(1 / 2)
    out_chk[[as.character(K0)]] <- list(
      K = K0, x = des$x, w = des$w, det = det_loc, efficiency = eff
    )
  }
  out_chk
}, error = function(e) list(error = conditionMessage(e)))

run_case <- function(label, k_lo, k_hi, k_pts) {
  tryCatch({
    setTimeLimit(elapsed = 1500, transient = TRUE)
    t0 <- proc.time()[["elapsed"]]
    fit <- minimax(
      formula = ~ V * x / (K + x),
      predvars = "x",
      parvars = c("V", "K"),
      lx = 0, ux = 1,
      lp = c(1, k_lo), up = c(1, k_hi),
      standardized = TRUE,
      localdes = LD,
      k = k_pts,
      iter = 300,
      n.grid = 0,
      ICA.control = list(rseed = 1, checkfreq = Inf)
    )
    wall <- proc.time()[["elapsed"]] - t0
    setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
    e <- fit$evol[[length(fit$evol)]]
    list(
      label = label,
      status = "PASS",
      k_lo = k_lo,
      k_hi = k_hi,
      k_pts = k_pts,
      x = as.numeric(e$x),
      w = as.numeric(e$w),
      min_cost = as.numeric(e$min_cost),
      iterations = length(fit$evol),
      wall_s = wall
    )
  }, error = function(e) {
    setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
    list(
      label = label,
      status = "NOT_RUN",
      k_lo = k_lo,
      k_hi = k_hi,
      k_pts = k_pts,
      error = conditionMessage(e)
    )
  })
}

res_1_10 <- run_case("1_10", 1.0, 10.0, 2L)
res_01_1 <- run_case("0.1_1", 0.1, 1.0, 3L)

payload <- list(
  run_id = Sys.getenv("GITHUB_RUN_ID"),
  icaod_version = as.character(packageVersion("ICAOD")),
  r_version = R.version.string,
  localdes_check = check_local,
  cases = list("1_10" = res_1_10, "0.1_1" = res_01_1)
)
write_json(payload, file.path(out, "icaod_mm.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
