out <- Sys.getenv("R_ORACLE_OUT"); options(digits=17)
data <- list(chickwts=datasets::chickwts, OrchardSprays=datasets::OrchardSprays)
for (name in names(data)) write.csv(data[[name]], file.path(out,paste0(name,".csv")), row.names=FALSE)
fits <- list(H55=quote(lm(weight ~ feed, data=datasets::chickwts)),
             H56=quote(lm(decrease ~ factor(rowpos) + factor(colpos) + treatment, data=datasets::OrchardSprays)))
results <- lapply(fits, function(call) tryCatch({
  fit <- eval(call); a <- anova(fit); cc <- summary(fit)$coefficients; i <- seq_len(nrow(a)-1)
  list(columns=colnames(model.matrix(fit)), coef=unname(cc[,1]), se=unname(cc[,2]),
       anova=list(terms=rownames(a)[i], df=a$Df[i], f=a$`F value`[i], p=a$`Pr(>F)`[i]))
}, error=function(e) list(error=conditionMessage(e))))
jsonlite::write_json(results,file.path(out,"r.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
