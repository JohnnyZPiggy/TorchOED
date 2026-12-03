remotes::install_version("ICAOD", version="1.0.2", upgrade="never")
stopifnot(packageVersion("ICAOD") == package_version("1.0.2"))
out <- Sys.getenv("R_ORACLE_OUT")
fns <- c("minimax", "locally", "robust", "sensminimax", "sensbayes")
sig <- unlist(lapply(fns, function(f) c(paste0("## ICAOD::", f),
  tryCatch(deparse(args(getExportedValue("ICAOD", f))), error=function(e) paste("ERROR:", conditionMessage(e))), "")))
writeLines(sig, file.path(out, "formals.txt"))
db <- tools::Rd_db("ICAOD")
writeLines(sort(names(db)), file.path(out, "rd_names.txt"))
for (f in intersect(c("minimax.Rd", "sensminimax.Rd"), names(db))) {
  tools::Rd2txt(db[[f]], out=file.path(out, sub("\\.Rd$", "_help.txt", f)), options=list(underline_titles=FALSE))
}
