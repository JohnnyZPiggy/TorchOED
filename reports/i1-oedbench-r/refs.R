remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)
out <- Sys.getenv("R_ORACLE_OUT")
d <- read.csv("reports/i1-oedbench-r/Fx.csv", stringsAsFactors=FALSE)
B_all <- jsonlite::fromJSON("reports/i1-oedbench-r/B.json", simplifyMatrix=TRUE)
probs <- jsonlite::fromJSON("benchmarks/oedbench/problems.json", simplifyDataFrame=FALSE)$problems
results <- list()
for (p in probs) {
  Fx <- jsonlite::fromJSON(paste0("[", paste(d$features[d$k == p$k], collapse=","), "]"))
  crit <- p$criterion
  call_crit <- if (crit == "I") "A" else crit
  if (crit == "I") Fx <- Fx %*% solve(chol(as.matrix(B_all[[as.character(p$k)]])))
  result <- od_REX(Fx, crit=call_crit, eff=1-1e-10, t.max=120)
  scalars <- result[vapply(result, function(x) is.atomic(x) && is.numeric(x) && length(x)==1, logical(1))]
  call_str <- if (crit == "I") sprintf('od_REX(Fx %%*%% solve(chol(B_%d)), crit="A", eff=1-1e-10, t.max=120)', p$k) else sprintf('od_REX(Fx, crit="%s", eff=1-1e-10, t.max=120)', crit)
  results[[p$id]] <- list(id=p$id, criterion=crit, call=call_str, weights=result$w.best, scalars=scalars)
}
jsonlite::write_json(results, file.path(out, "r.json"), digits=NA, auto_unbox=TRUE, pretty=TRUE)
capture.output(sessionInfo(), file=file.path(out, "sessionInfo.txt"))
