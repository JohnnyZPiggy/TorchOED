remotes::install_version("OptimalDesign", version="1.0.1", upgrade="never")
stopifnot(packageVersion("OptimalDesign") == package_version("1.0.1"))
library(OptimalDesign)

out <- Sys.getenv("R_ORACLE_OUT")
raw <- jsonlite::fromJSON("reports/i1-catalogue-ball/catalogue.json", simplifyDataFrame=FALSE)$entries
entries <- lapply(raw, function(e) list(id=e$id, family=e$family, k=e$k, model=e$model, criterion=e$criterion))

pair_prods <- function(X) {
  idx <- combn(ncol(X), 2)
  do.call(cbind, lapply(seq_len(ncol(idx)), function(j) X[, idx[1, j]] * X[, idx[2, j]]))
}

build_design <- function(family, k, model) {
  if (family == "ball-grid5") {
    G <- unname(as.matrix(expand.grid(rep(list(c(-1, -0.5, 0, 0.5, 1)), k))))
    X <- G[rowSums(G^2) <= 1 + 1e-12, , drop=FALSE]
    Fx <- if (model == "linear") cbind(1, X) else if (model == "interaction") cbind(1, X, pair_prods(X)) else cbind(1, X, X^2, pair_prods(X))
  } else if (family == "cube-grid3") {
    X <- unname(as.matrix(expand.grid(rep(list(c(-1, 0, 1)), k))))
    Fx <- if (model == "linear") cbind(1, X) else if (model == "interaction") cbind(1, X, pair_prods(X)) else cbind(1, X, X^2, pair_prods(X))
  } else {
    G <- unname(as.matrix(expand.grid(rep(list(0:4), k))))
    X <- G[rowSums(G) == 4, , drop=FALSE] / 4
    Fx <- if (model == "linear") X else cbind(X, pair_prods(X))
  }
  list(X=X, Fx=unname(Fx))
}

cache <- new.env(parent=emptyenv())
results <- list()
for (e in entries) {
  key <- paste(e$family, e$k, e$model, sep=":")
  if (!exists(key, envir=cache, inherits=FALSE)) {
    assign(key, build_design(e$family, e$k, e$model), envir=cache)
  }
  des <- get(key, envir=cache, inherits=FALSE)
  X <- des$X
  Fx <- des$Fx
  crit <- e$criterion
  if (crit == "I") {
    B <- crossprod(Fx) / nrow(Fx)
    res <- od_REX(Fx %*% solve(chol(B)), crit="A", eff=1-1e-9, t.max=60)
    call_str <- 'od_REX(Fx %*% solve(chol(B)), crit="A", eff=1-1e-9, t.max=60)'
  } else {
    res <- od_REX(Fx, crit=crit, eff=1-1e-9, t.max=60)
    call_str <- sprintf('od_REX(Fx, crit="%s", eff=1-1e-9, t.max=60)', crit)
  }
  idx <- which(res$w.best > 0)
  results[[e$id]] <- list(
    m=nrow(Fx),
    p=ncol(Fx),
    points=X[idx, , drop=FALSE],
    weights=as.numeric(res$w.best[idx]),
    Phi.best=as.numeric(res$Phi.best),
    t.act=as.numeric(res$t.act),
    call=call_str
  )
}
jsonlite::write_json(results, file.path(out, "r.json"), digits=NA, auto_unbox=TRUE, pretty=TRUE)
