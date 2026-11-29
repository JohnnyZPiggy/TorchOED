remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)
out <- Sys.getenv("R_ORACLE_OUT")
d <- read.csv("reports/w21-optimaldesign-rounding/weights.csv", stringsAsFactors=FALSE)
results <- list()
for (i in seq_len(nrow(d))) {
  w <- jsonlite::fromJSON(d$weights[i]); n <- d$n[i]
  results[[i]] <- tryCatch(list(id=d$id[i], n=n, call=sprintf("od_PUK(w, %d)", n), status="PASS", result=od_PUK(w, n)), error=function(e) list(id=d$id[i], n=n, call=sprintf("od_PUK(w, %d)", n), status="NOT_RUN", error=conditionMessage(e)))
}
jsonlite::write_json(list(run_id=Sys.getenv("GITHUB_RUN_ID"), R=R.version.string, OptimalDesign=as.character(packageVersion("OptimalDesign")), rows=results), file.path(out,"r.json"), digits=NA, auto_unbox=TRUE, pretty=TRUE)
capture.output(print(od_PUK), file=file.path(out,"od_PUK_source.txt"))
capture.output(sessionInfo(), file=file.path(out,"sessionInfo.txt"))
