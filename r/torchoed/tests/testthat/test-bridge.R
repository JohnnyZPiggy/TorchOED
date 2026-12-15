py <- reticulate::import("torchoed_mcp.tools")

test_that("generate matches the direct Python result", {
  direct <- py$generate(list(3L, 3L), "quadratic", 9L, "D", 0L)
  runs <- toe_generate(c(3L, 3L), "quadratic", 9L, seed = 0L)
  expect_identical(dim(runs), c(9L, 2L))
  expect_identical(names(runs), c("x1", "x2"))
  expect_identical(unname(as.matrix(runs)),
                   do.call(rbind, lapply(direct$runs, unlist)))
  expect_identical(attr(runs, "ids"), as.integer(unlist(direct$ids)) + 1L)
  for (name in names(direct)) {
    value <- direct[[name]]
    if (is.numeric(value) && length(value) == 1L)
      expect_identical(attr(runs, name), value)
  }
})

test_that("evaluate fit compare and profile match Python", {
  runs <- as.matrix(expand.grid(x1 = c(-1, 0, 1), x2 = c(-1, 0, 1)))
  rows <- lapply(seq_len(nrow(runs)), function(i) as.list(unname(runs[i, ])))
  y <- 1 + runs[, 1] - 2*runs[, 2] + 0.5*runs[, 1]*runs[, 2]
  fitted <- toe_fit(as.data.frame(runs), y, "quadratic")
  expect_identical(fitted, py$fit(rows, as.list(y), "quadratic"))
  expect_equal(unlist(fitted$coef), c(1, 1, -2, 0, 0, 0.5), tolerance = 1e-12)
  expect_identical(toe_evaluate(runs, "quadratic"), py$evaluate(rows, "quadratic"))
  expect_identical(toe_compare(c(3L, 3L), "linear", list(6L, 9L)),
                   py$compare(list(3L, 3L), "linear", list(6L, 9L), "D", 0L))
  direct <- py$profile(rows, as.list(y), "quadratic", 0L,
                       list(0, 0), list(-1, 0, 1))
  expected <- data.frame(x = c(-1, 0, 1), fit = unlist(direct$fit),
    se = unlist(direct$se), ci = I(do.call(rbind, lapply(direct$ci, unlist))),
    pi = I(do.call(rbind, lapply(direct$pi, unlist))), t = direct$t)
  expect_identical(toe_profile(runs, y, "quadratic", 0L, c(0, 0), c(-1, 0, 1)),
                   expected)
})

test_that("Python errors propagate", {
  expect_error(toe_generate(c(3L, 3L), "cubic", 9L), "model must be one of")
})

test_that("studio replays the published Studio examples", {
  path <- file.path(dirname(reticulate::import("torchoed_studio")$`__file__`),
                    "static", "replay.json")
  entries <- jsonlite::read_json(path, simplifyVector = FALSE)
  expect_length(entries, 15L)
  .norm <- function(x) {
    if (!is.list(x)) return(x)
    if (!is.null(names(x))) return(lapply(x[order(names(x))], .norm))
    if (length(x) > 0L &&
        all(vapply(x, function(e) is.atomic(e) && length(e) == 1L, logical(1))))
      return(unlist(x))
    lapply(x, .norm)
  }
  for (key in names(entries)) {
    endpoint <- sub(".* /api/", "", key)
    request <- entries[[key]]$request
    result <- toe_studio(endpoint, request)
    expect_identical(result, py$studio(endpoint, request))
    expected <- entries[[key]]$response
    if (endpoint == "pareto") {  # solver residual near 1e-8: compare absolutely
      expect_lte(abs(result$max_gap - expected$max_gap), 1e-10)
      result$max_gap <- expected$max_gap <- NULL
    }
    expect_equal(.norm(result), .norm(expected), tolerance = 1e-10, info = key)
  }
  expect_error(toe_studio("delete", list()), "endpoint must be one of")
})
