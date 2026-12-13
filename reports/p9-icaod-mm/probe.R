remotes::install_version("ICAOD", version = "1.0.2", upgrade = "never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
setTimeLimit(elapsed = 1500, transient = TRUE)

prior <- ICAOD::uniform(lower = c(0.5, 0.1), upper = c(1.5, 10))
stopifnot(inherits(prior, "cprior"))
fims <- ICAOD:::check_common_args(
  fimfunc = NULL, formula = ~ V*x/(K+x), predvars = "x", parvars = c("V", "K"),
  family = gaussian(), lx = 0, ux = 1, iter = 1, k = 2,
  paramvectorized = FALSE, prior = prior, x = NULL, user_crtfunc = NULL, user_sensfunc = NULL
)
localdes <- function(V, K) list(x = c(K / (2*K + 1), 1), w = c(0.5, 0.5))
criterion <- ICAOD:::create_criterion_minimax(
  FIM = fims$fimfunc_formula, type = "standardized",
  lp = prior$lower, up = prior$upper, localdes = ICAOD:::create_localdes(c("V","K"), localdes),
  npar = 2, crt_type = "D", is.only.w = FALSE, user_crtfunc2 = NULL
)$crfunc
checks <- lapply(c(0.5, 5), function(K) {
  design <- localdes(1, K)
  efficiency <- criterion(q = c(design$x, design$w), param = c(1, K), npred = 1)
  stopifnot(length(efficiency) == 1, abs(efficiency - 1) <= 1e-8)
  list(K = K, efficiency = efficiency)
})
jsonlite::write_json(list(icaod = as.character(packageVersion("ICAOD")), checks = checks),
                     file.path(Sys.getenv("R_ORACLE_OUT"), "fixed-efficiency.json"),
                     auto_unbox = TRUE, pretty = TRUE, digits = NA)
