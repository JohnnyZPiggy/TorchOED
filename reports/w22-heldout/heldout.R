remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)
out <- Sys.getenv("R_ORACLE_OUT")
results <- list()
for (id in c("H60", "H61")) {
  Fx <- as.matrix(read.csv(paste0("reports/w22-heldout/Fx_",id,".csv")))
  results[[id]] <- tryCatch({ r <- od_REX(Fx,crit="D");list(status="PASS",call='od_REX(Fx, crit="D")',weights=r$w.best) },error=function(e) list(status="NOT_RUN",error=conditionMessage(e)))
}
jsonlite::write_json(list(run_id=Sys.getenv("GITHUB_RUN_ID"),source_sha=Sys.getenv("GITHUB_SHA"),R=R.version.string,OptimalDesign=as.character(packageVersion("OptimalDesign")),cases=results),file.path(out,"r.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
capture.output(sessionInfo(),file=file.path(out,"sessionInfo.txt"))
