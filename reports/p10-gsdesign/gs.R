suppressPackageStartupMessages({
  library(gsDesign)
  library(jsonlite)
})

out_dir <- Sys.getenv("R_ORACLE_OUT", unset = ".")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

run_case <- function(id, k, timing, sfu_name, sfu_fn, sfupar = 0) {
  d <- gsDesign::gsDesign(
    k = k,
    test.type = 1,
    alpha = 0.025,
    beta = 0.1,
    timing = timing,
    sfu = sfu_fn,
    sfupar = sfupar,
    n.fix = 1
  )
  list(
    id = id,
    k = k,
    timing = as.numeric(d$timing),
    sfu = sfu_name,
    sfupar = sfupar,
    alpha = 0.025,
    beta = 0.1,
    upper_bounds = as.numeric(d$upper$bound),
    inflation = as.numeric(max(d$n.I)),
    cum_alpha_h0 = as.numeric(cumsum(d$upper$prob[, 1]))
  )
}

cases <- list(
  run_case("a", 3L, c(1/3, 2/3, 1), "sfLDOF", sfLDOF, 0),
  run_case("b", 3L, c(1/3, 2/3, 1), "sfLDPocock", sfLDPocock, 0),
  run_case("c", 5L, c(1/5, 2/5, 3/5, 4/5, 1), "sfLDOF", sfLDOF, 0),
  run_case("d", 3L, c(0.3, 0.6, 1.0), "sfHSD", sfHSD, -4),
  run_case("e", 4L, c(0.25, 0.5, 0.75, 1.0), "sfHSD", sfHSD, 1)
)

payload <- list(
  gsDesign_version = as.character(packageVersion("gsDesign")),
  R_version = R.version.string,
  cases = cases
)

write_json(
  payload,
  file.path(out_dir, "results.json"),
  digits = 15,
  auto_unbox = TRUE,
  pretty = TRUE
)
