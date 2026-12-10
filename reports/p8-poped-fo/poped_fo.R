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

eval_case <- function(db, ks) {
  out <- list()
  for (k in ks) {
    res <- tryCatch({
      fim <- evaluate.fim(db, fim.calc.type = k)
      list(
        fim_calc_type = k,
        ok = TRUE,
        dim = dim(fim),
        rownames = rownames(fim),
        colnames = colnames(fim),
        matrix = unname(lapply(seq_len(nrow(fim)), function(i) as.numeric(fim[i, ])))
      )
    }, error = function(e) {
      list(fim_calc_type = k, ok = FALSE, error = conditionMessage(e))
    })
    out[[as.character(k)]] <- res
  }
  out
}

db1 <- create.poped.database(
  ff_fun = ff_onecomp,
  fg_fun = fg_onecomp,
  fError_fun = feps_add_onecomp,
  bpop = c(CL = 1, V = 1),
  d = c(CL = 0.1, V = 0.1),
  sigma = c(0.01),
  groupsize = 1,
  xt = c(0.5, 2),
  a = c(DOSE = 1)
)

db2 <- create.poped.database(
  ff_fun = ff_onecomp,
  fg_fun = fg_onecomp,
  fError_fun = feps_add_onecomp,
  bpop = c(CL = 1, V = 1),
  d = c(CL = 0.1, V = 0.1),
  sigma = c(0.01),
  groupsize = c(1, 1, 1),
  m = 3,
  xt = list(c(0.25), c(1), c(2)),
  a = list(c(DOSE = 1), c(DOSE = 1), c(DOSE = 1))
)

out_dir <- Sys.getenv("R_ORACLE_OUT", unset = ".")
payload <- list(
  poped_version = as.character(packageVersion("PopED")),
  r_version = R.version.string,
  case1 = eval_case(db1, c(0, 1, 2, 4, 5, 6, 7)),
  case2 = eval_case(db2, c(0, 1))
)
write_json(payload, file.path(out_dir, "results.json"), auto_unbox = TRUE, pretty = TRUE, digits = 15)
