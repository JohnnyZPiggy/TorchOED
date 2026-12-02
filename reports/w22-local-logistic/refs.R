remotes::install_version("ICAOD",version="1.0.2",upgrade="never")
stopifnot(packageVersion("ICAOD")==package_version("1.0.2"))
library(ICAOD)
fit <- locally(formula=~exp(b0+b1*x)/(1+exp(b0+b1*x)),
  predvars="x",parvars=c("b0","b1"),family="binomial",lx=0,ux=6,
  iter=40,x=c(1,2,3),inipars=c(-4,1.3333),
  ICA.control=list(rseed=1,checkfreq=Inf))
out <- Sys.getenv("R_ORACLE_OUT")
jsonlite::write_json(list(weights=unname(unlist(fit$design[1,c("w1","w2","w3")])),
  negative_logdet=fit$design$min_cost[1]),file.path(out,"r.json"),
  digits=NA,auto_unbox=TRUE,pretty=TRUE)
capture.output(sessionInfo(),file=file.path(out,"sessionInfo.txt"))
