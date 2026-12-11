suppressPackageStartupMessages({
  library(gsDesign)
  library(jsonlite)
})

out_dir <- Sys.getenv("R_ORACLE_OUT", unset = ".")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

run_case <- function(id, k, test_type, timing, sfu_name, sfu_fn, sfupar, sfl_name, sfl_fn, sflpar) {
  d <- gsDesign::gsDesign(
    k = k,
    test.type = test_type,
    alpha = 0.025,
    beta = 0.1,
    timing = timing,
    sfu = sfu_fn,
    sfupar = sfupar,
    sfl = sfl_fn,
    sflpar = sflpar,
    n.fix = 1
  )
  list(
    id = id,
    k = k,
    test.type = test_type,
    timing = as.numeric(d$timing),
    sfu = sfu_name,
    sfupar = sfupar,
    sfl = sfl_name,
    sflpar = sflpar,
    alpha = 0.025,
    beta = 0.1,
    upper_bound = as.numeric(d$upper$bound),
    lower_bound = as.numeric(d$lower$bound),
    inflation = as.numeric(max(d$n.I)),
    upper_spend = as.numeric(d$upper$spend),
    lower_spend = as.numeric(d$lower$spend)
  )
}

cases <- list(
  run_case("a", 3L, 4L, c(1/3, 2/3, 1), "sfLDOF", sfLDOF, 0, "sfHSD", sfHSD, -2),
  run_case("b", 3L, 3L, c(1/3, 2/3, 1), "sfLDOF", sfLDOF, 0, "sfHSD", sfHSD, -2),
  run_case("c", 4L, 4L, c(0.25, 0.5, 0.75, 1.0), "sfHSD", sfHSD, -4, "sfHSD", sfHSD, -2),
  run_case("d", 5L, 4L, c(0.2, 0.4, 0.6, 0.8, 1.0), "sfLDPocock", sfLDPocock, 0, "sfHSD", sfHSD, 1)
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
