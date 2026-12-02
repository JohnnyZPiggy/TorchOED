remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)
out <- Sys.getenv("R_ORACLE_OUT")
d <- read.csv("reports/w21-heldout/Fx.csv", stringsAsFactors=FALSE)
results <- list()
for (id in c("H57", "H58", "H59")) {
  Fx <- do.call(rbind, lapply(d$features[d$problem == id], jsonlite::fromJSON))
  crit <- c(H57="D", H58="A", H59="I")[[id]]
  results[[id]] <- tryCatch({ result <- od_REX(Fx, crit=crit); list(status="PASS", criterion=crit, call=sprintf('od_REX(Fx, crit="%s")',crit), weights=result$w.best) }, error=function(e) list(status="NOT_RUN", criterion=crit, call=sprintf('od_REX(Fx, crit="%s")',crit), error=conditionMessage(e)))
}
jsonlite::write_json(results, file.path(out,"r.json"), digits=NA, auto_unbox=TRUE, pretty=TRUE)
capture.output(sessionInfo(), file=file.path(out,"sessionInfo.txt"))
