library(PopED)
library(jsonlite)

ff_onecomp <- function(model_switch, xt, parameters, poped.db) {
  with(as.list(parameters), {
    y <- (DOSE / V) * exp(-(CL / V) * xt)
    return(list(y = y, poped.db = poped.db))
  })
}

fg_onecomp <- function(x, a, bpop, b, bocc) {
  c(CL = bpop[1] * exp(b[1]), V = bpop[2] * exp(b[2]), DOSE = a[1])
}

feps_add_onecomp <- function(model_switch, xt, parameters, epsi, poped.db) {
  ret <- do.call(poped.db$model$ff_pointer, list(model_switch, xt, parameters, poped.db))
  y <- ret[[1]] + epsi[, 1]
  return(list(y = y, poped.db = ret[[2]]))
}

T_grid <- c(0.25, 0.5, 1, 2, 4, 6, 8, 12)
combs <- combn(T_grid, 3)

make_db <- function(xt_vec) {
  create.poped.database(
    ff_fun = ff_onecomp,
    fg_fun = fg_onecomp,
    fError_fun = feps_add_onecomp,
    bpop = c(CL = 1, V = 1),
    d = c(CL = 0.1, V = 0.1),
    sigma = c(0.01),
    groupsize = 1,
    xt = xt_vec,
    discrete_xt = list(T_grid),
    a = c(DOSE = 1)
  )
}

schedules <- vector("list", ncol(combs))
for (g in seq_len(ncol(combs))) {
  xt_g <- as.numeric(combs[, g])
  db_g <- make_db(xt_g)
  fim <- evaluate.fim(db_g, fim.calc.type = 1)
  schedules[[g]] <- list(
    index = g - 1L,
    xt = xt_g,
    rownames = rownames(fim),
    colnames = colnames(fim),
    fim = unname(lapply(seq_len(nrow(fim)), function(i) as.numeric(fim[i, ])))
  )
}

db_opt <- make_db(c(0.25, 2, 12))
opt_res <- tryCatch({
  out_opt <- poped_optim(
    db_opt,
    opt_xt = TRUE,
    fim.calc.type = 1,
    d_switch = 1,
    ofv_calc_type = 1,
    out_file = ""
  )
  xt_opt <- as.numeric(out_opt$poped.db$design$xt)
  fim_opt <- evaluate.fim(out_opt$poped.db, fim.calc.type = 1)
  list(
    ok = TRUE,
    xt = xt_opt,
    ofv = as.numeric(out_opt$ofv),
    ofv_calc_type = 1L,
    ofv_definition = "PopED ofv_calc_type=1: det(FIM) (D-optimality; logdet computed as determinant(FIM, logarithm=TRUE)$modulus)",
    logdet_fim = as.numeric(determinant(fim_opt, logarithm = TRUE)$modulus)
  )
}, error = function(e) {
  list(ok = FALSE, error = conditionMessage(e))
})

out_dir <- Sys.getenv("R_ORACLE_OUT", unset = ".")
payload <- list(
  run_id = Sys.getenv("GITHUB_RUN_ID"),
  poped_version = as.character(packageVersion("PopED")),
  r_version = R.version.string,
  time_grid = T_grid,
  n_samples = 3L,
  fim_calc_type = 1L,
  schedules = schedules,
  poped_optim = opt_res
)
write_json(payload, file.path(out_dir, "poped_fims.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
