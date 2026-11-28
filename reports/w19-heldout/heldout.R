out <- Sys.getenv("R_ORACLE_OUT"); options(digits=17)
data <- list(ToothGrowth=datasets::ToothGrowth,PlantGrowth=datasets::PlantGrowth,cars=datasets::cars)
for (name in names(data)) write.csv(data[[name]], file.path(out,paste0(name,".csv")), row.names=FALSE)
h52 <- tryCatch({
  fit <- lm(len ~ supp * factor(dose), data=datasets::ToothGrowth); a <- anova(fit); cc <- summary(fit)$coefficients
  list(columns=colnames(model.matrix(fit)), coef=unname(cc[,1]), se=unname(cc[,2]),
       anova=list(terms=rownames(a)[1:3], df=a$Df[1:3], f=a$`F value`[1:3], p=a$`Pr(>F)`[1:3]))
}, error=function(e) list(error=conditionMessage(e)))
h53 <- tryCatch({
  fit <- lm(weight ~ group, data=datasets::PlantGrowth); points <- data.frame(group=levels(datasets::PlantGrowth$group))
  list(groups=points$group, confidence=predict(fit,newdata=points,interval="confidence",se.fit=TRUE,level=.95),
       prediction=predict(fit,newdata=points,interval="prediction",level=.95))
}, error=function(e) list(error=conditionMessage(e)))
h54 <- tryCatch({
  set.seed(20261203); idx <- matrix(sample.int(50,50*999,replace=TRUE),50)
  write.table(idx,file.path(out,"indices.csv"),sep=",",row.names=FALSE,col.names=FALSE)
  fit <- lm(dist ~ speed, data=datasets::cars); r <- residuals(fit)/sqrt(1-hatvalues(fit)); r <- r-mean(r)
  coefs <- sapply(seq_len(ncol(idx)),function(j) coef(lm(I(fitted(fit)+r[idx[,j]]) ~ speed,data=datasets::cars)))
  list(coef=t(unname(coefs)), lower=unname(apply(coefs,1,quantile,probs=.025,type=7)), upper=unname(apply(coefs,1,quantile,probs=.975,type=7)))
}, error=function(e) list(error=conditionMessage(e)))
jsonlite::write_json(list(H52=h52,H53=h53,H54=h54),file.path(out,"r.json"),digits=NA,auto_unbox=TRUE,pretty=TRUE)
