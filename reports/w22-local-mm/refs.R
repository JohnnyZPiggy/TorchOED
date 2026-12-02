remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)
set.seed(0)
out <- Sys.getenv("R_ORACLE_OUT")
d <- read.csv("reports/w22-local-mm/inputs.csv")
Fx <- as.matrix(d[c("dV", "dK")])
fit <- od_REX(Fx, crit="D", eff=1-1e-12)
jsonlite::write_json(list(model="Michaelis-Menten V=K=1", seed=0,
  weights=fit$w.best, Phi.best=fit$Phi.best), file.path(out,"r.json"),
  digits=NA, auto_unbox=TRUE, pretty=TRUE)
capture.output(sessionInfo(), file=file.path(out,"sessionInfo.txt"))
