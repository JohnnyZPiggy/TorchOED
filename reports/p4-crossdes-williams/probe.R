if (!requireNamespace("crossdes", quietly = TRUE)) install.packages("crossdes", repos = "https://cloud.r-project.org")
library(crossdes)
out <- Sys.getenv("R_ORACLE_OUT")
one <- function(t) tryCatch(list(status = "PASS", t = t, design = unname(williams(t))),
  error = function(e) list(status = "NOT_RUN", t = t, error = conditionMessage(e)))
res <- list(crossdes = as.character(packageVersion("crossdes")), williams = lapply(2:9, one))
jsonlite::write_json(res, file.path(out, "williams.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
capture.output(sessionInfo(), file = file.path(out, "sessionInfo.txt"))
