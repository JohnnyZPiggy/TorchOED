g <- read.csv('reports/w21-ftail-r/grid.csv')
out <- Sys.getenv('R_ORACLE_OUT')
p <- ifelse(g$family == 'F', pf(g$value, g$d1, g$d2, lower.tail=FALSE, log.p=TRUE), log(2)+pt(g$value, g$d2, lower.tail=FALSE, log.p=TRUE))
cat(paste0('[', paste(sprintf('"%.17g"', p), collapse=','), ']\n'), file=file.path(out, 'r.json'))
