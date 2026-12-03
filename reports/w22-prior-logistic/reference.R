remotes::install_version("ICAOD", version="1.0.2", upgrade="never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
library(ICAOD)
out <- Sys.getenv("R_ORACLE_OUT")
z <- jsonlite::fromJSON("reports/w22-prior-logistic/inputs.json")
ans <- list()
for (kind in z$criteria) {
  Bfixed <- function(a,b,fimfunc) {
    if (kind=="A") diag(2) else fimfunc(x=z$x,w=rep(1/3,3),a=a,b=b)
  }
  crt <- if (kind=="D") NULL else function(x,w,a,b,fimfunc) {
    sum(diag(Bfixed(a,b,fimfunc) %*% solve(fimfunc(x=x,w=w,a=a,b=b))))
  }
  sens <- if (kind=="D") NULL else function(xi_x,x,w,a,b,fimfunc) {
    H <- solve(fimfunc(x=x,w=w,a=a,b=b)); B <- Bfixed(a,b,fimfunc)
    Mx <- fimfunc(x=xi_x,w=1,a=a,b=b)
    sum(diag(H %*% Mx %*% H %*% B))-sum(diag(H %*% B))
  }
  ans[[kind]] <- tryCatch({
    setTimeLimit(elapsed=600,transient=TRUE)
    fit <- robust(formula=~1/(1+exp(-b*(x-a))),predvars="x",parvars=c("a","b"),
      family=binomial(),lx=-5,ux=5,prob=z$prob,parset=z$parset,
      x=z$x,iter=150,k=3,ICA.control=list(rseed=1),crtfunc=crt,sensfunc=sens)
    e <- fit$evol[[length(fit$evol)]]
    list(status="PASS",x=e$x,weights=e$w,cost=e$min_cost,iterations=length(fit$evol),
      algorithm=fit$alg,criterion=kind,call="robust fixed-x logistic;iter150;rseed1")
  },error=function(e) list(status="NOT_RUN",criterion=kind,error=conditionMessage(e)))
  setTimeLimit(cpu=Inf,elapsed=Inf,transient=FALSE)
}
jsonlite::write_json(ans,file.path(out,"r.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
capture.output(sessionInfo(),file=file.path(out,"sessionInfo.txt"))
