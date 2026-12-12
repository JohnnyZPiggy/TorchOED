remotes::install_version("ICAOD", version = "1.0.2", upgrade = "never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
library(ICAOD)
library(jsonlite)

out <- Sys.getenv("R_ORACLE_OUT", unset = ".")
setTimeLimit(elapsed = 1500, transient = TRUE)

ns <- asNamespace("ICAOD")
fns <- ls(ns)
hits <- list()
for (nm in fns) {
  obj <- get(nm, envir = ns)
  if (is.function(obj)) {
    txt <- paste(deparse(obj), collapse = "\n")
    if (grepl("localdes|Efficiency value|standardized|local_des", txt)) {
      hits[[nm]] <- txt
    }
  }
}

lines <- c("=== Matching ICAOD::: functions ===")
for (nm in names(hits)) {
  lines <- c(lines, paste0("\n--- ", nm, " ---"), hits[[nm]])
}
writeLines(lines, file.path(out, "icaod_internals.txt"))

# Also capture help text for minimax
rd <- utils:::.getHelpFile(help("minimax", package = "ICAOD"))
help_txt <- capture.output(tools::Rd2txt(rd))
writeLines(help_txt, file.path(out, "minimax_help.txt"))

# Test candidate localdes conventions with a tiny 1-iter minimax call at K=0.5 and K=5
test_ld <- function(label, ld_fn) {
  res <- list()
  for (K0 in c(0.5, 5.0)) {
    ans <- tryCatch({
      fit <- minimax(
        formula = ~ V * x / (K + x),
        predvars = "x",
        parvars = c("V", "K"),
        lx = 0, ux = 1,
        lp = c(1, K0), up = c(1, K0),
        k = 2,
        iter = 1,
        n.grid = 2,
        standardized = TRUE,
        localdes = ld_fn,
        ICA.control = list(rseed = 1, checkfreq = Inf, ncount = 4)
      )
      e <- fit$evol[[length(fit$evol)]]
      list(ok = TRUE, min_cost = e$min_cost, x = e$x, w = e$w)
    }, error = function(e) list(ok = FALSE, error = conditionMessage(e)))
    res[[as.character(K0)]] <- ans
  }
  res
}

# Candidate A: function(x) returning c(x1, x2, w1) or c(x1, x2, w1, w2)
# Candidate B: function(V, K) returning list(x=..., w=...)
# Candidate C: function(par) returning c(x1, x2, w1) where par = c(V, K)
tests <- list(
  vec_in_vec3_out = test_ld("vec_in_vec3_out", function(x) { K <- x[2]; c(K / (2 * K + 1), 1, 0.5) }),
  vec_in_vec4_out = test_ld("vec_in_vec4_out", function(x) { K <- x[2]; c(K / (2 * K + 1), 1, 0.5, 0.5) }),
  vec_in_list_out = test_ld("vec_in_list_out", function(x) { K <- x[2]; list(x = c(K / (2 * K + 1), 1), w = c(0.5, 0.5)) }),
  args_in_vec3_out = test_ld("args_in_vec3_out", function(V, K) c(K / (2 * K + 1), 1, 0.5)),
  args_in_vec4_out = test_ld("args_in_vec4_out", function(V, K) c(K / (2 * K + 1), 1, 0.5, 0.5)),
  args_in_list_out = test_ld("args_in_list_out", function(V, K) list(x = c(K / (2 * K + 1), 1), w = c(0.5, 0.5)))
)

setTimeLimit(cpu = Inf, elapsed = Inf, transient = FALSE)
write_json(list(
  run_id = Sys.getenv("GITHUB_RUN_ID"),
  icaod_version = as.character(packageVersion("ICAOD")),
  r_version = R.version.string,
  matching_functions = names(hits),
  tests = tests
), file.path(out, "probe.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
