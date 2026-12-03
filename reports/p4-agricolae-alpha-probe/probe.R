if (!requireNamespace("agricolae", quietly = TRUE)) install.packages("agricolae", repos = "https://cloud.r-project.org")
library(agricolae)
out <- Sys.getenv("R_ORACLE_OUT")
calls <- list(
  default_12_4 = quote(design.alpha(trt = 1:12, k = 4, r = 2)),
  seed_12_4 = quote(design.alpha(trt = 1:12, k = 4, r = 2, seed = 1)),
  frozen_12_4 = quote(design.alpha(trt = seq_len(12), k = 4, r = 2, seed = 1, serie = 2)),
  letters_12_4 = quote(design.alpha(trt = LETTERS[1:12], k = 4, r = 2, seed = 1, serie = 2)),
  frozen_20_5 = quote(design.alpha(trt = seq_len(20), k = 5, r = 2, seed = 1, serie = 2)))
res <- lapply(names(calls), function(nm) tryCatch({
  d <- eval(calls[[nm]])
  list(name = nm, call = deparse(calls[[nm]]), status = "PASS", fields = names(d), statistics = d$statistics, book = d$book)
}, error = function(e) list(name = nm, call = deparse(calls[[nm]]), status = "ERROR",
  error = conditionMessage(e), where = paste(deparse(conditionCall(e)), collapse = " "))))
jsonlite::write_json(res, file.path(out, "alpha_probe.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE, force = TRUE)
capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
