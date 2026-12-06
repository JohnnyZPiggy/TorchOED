.tools <- reticulate::import("torchoed_mcp.tools", delay_load = TRUE)

.rows <- function(runs) {
  runs <- as.matrix(runs)
  lapply(seq_len(nrow(runs)), function(i) as.list(unname(runs[i, ])))
}

toe_generate <- function(levels, model, n, criterion = "D", seed = 0L) {
  result <- .tools$generate(as.list(as.integer(levels)), model, as.integer(n),
                            criterion, as.integer(seed))
  runs <- as.data.frame(do.call(rbind, lapply(result$runs, unlist)))
  names(runs) <- paste0("x", seq_len(ncol(runs)))
  attr(runs, "ids") <- as.integer(unlist(result$ids)) + 1L
  for (name in names(result)) {
    value <- result[[name]]
    if (is.numeric(value) && length(value) == 1L) attr(runs, name) <- value
  }
  runs
}

toe_evaluate <- function(runs, model) .tools$evaluate(.rows(runs), model)

toe_compare <- function(levels, model, designs, criterion = "D", seed = 0L) {
  designs <- lapply(designs, function(d)
    if (length(d) == 1L) as.integer(d) else as.list(as.integer(d)))
  .tools$compare(as.list(as.integer(levels)), model, as.list(designs),
                 criterion, as.integer(seed))
}

toe_fit <- function(runs, y, model) {
  .tools$fit(.rows(runs), as.list(as.numeric(y)), model)
}

# factor uses Python's 0-based indexing.
toe_profile <- function(runs, y, model, factor, at, grid) {
  result <- .tools$profile(.rows(runs), as.list(as.numeric(y)), model,
                           as.integer(factor), as.list(at), as.list(grid))
  result <- lapply(result, function(value) {
    if (is.list(value) && length(value[[1L]]) > 1L)
      I(do.call(rbind, lapply(value, unlist))) else unlist(value)
  })
  data.frame(x = grid, result, check.names = FALSE)
}

# endpoint: one of "generate", "evaluate", "compare", "export", "import", "fit", "profile".
# body: the Studio HTTP API JSON request as a named R list (e.g. from jsonlite::read_json(simplifyVector = FALSE)).
toe_studio <- function(endpoint, body) .tools$studio(endpoint, body)
