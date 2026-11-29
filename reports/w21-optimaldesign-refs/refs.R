remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)
out <- Sys.getenv("R_ORACLE_OUT")
d <- read.csv("reports/w21-optimaldesign-refs/Fx.csv", stringsAsFactors=FALSE)
results <- list()
for (id in c("P1", "P2", "P3", "P4")) {
  Fx <- do.call(rbind, lapply(d$features[d$problem == id], jsonlite::fromJSON))
  crit <- c(P1="D", P2="D", P3="A", P4="I")[[id]]
  result <- od_REX(Fx, crit=crit, eff=1-1e-12)
  scalars <- result[vapply(result, function(x) is.atomic(x) && is.numeric(x) && length(x)==1, logical(1))]
  results[[id]] <- list(criterion=crit, call=sprintf('od_REX(Fx, crit="%s", eff=1-1e-12)', crit), weights=result$w.best, scalars=scalars)
}
jsonlite::write_json(results, file.path(out,"r.json"), digits=NA, auto_unbox=TRUE, pretty=TRUE)
capture.output(sessionInfo(), file=file.path(out,"sessionInfo.txt"))
