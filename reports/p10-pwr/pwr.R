suppressPackageStartupMessages({
  library(pwr)
  library(jsonlite)
})

out_dir <- Sys.getenv("R_ORACLE_OUT", unset = ".")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

c1 <- pwr::pwr.t.test(n = 20, d = 0.75, sig.level = 0.05, alternative = "two.sided")
c2 <- pwr::pwr.t.test(d = 0.3, power = 0.8, sig.level = 0.05, alternative = "two.sided")
c3 <- pwr::pwr.t.test(d = 0.5, power = 0.9, sig.level = 0.05, type = "paired", alternative = "two.sided")
c4 <- pwr::pwr.2p.test(h = 0.3, n = 80, sig.level = 0.05, alternative = "two.sided")
h5 <- pwr::ES.h(0.65, 0.45)
c5 <- pwr::pwr.2p.test(h = h5, power = 0.9, sig.level = 0.05, alternative = "two.sided")
c6 <- pwr::pwr.p.test(h = 0.2, power = 0.8, sig.level = 0.05, alternative = "two.sided")

cases <- list(
  list(id = "t_two_power", fn = "pwr.t.test", type = "two.sample", d = 0.75, n = as.numeric(c1$n), power = as.numeric(c1$power), sig.level = 0.05),
  list(id = "t_two_n", fn = "pwr.t.test", type = "two.sample", d = 0.3, n = as.numeric(c2$n), power = as.numeric(c2$power), sig.level = 0.05),
  list(id = "t_paired_n", fn = "pwr.t.test", type = "paired", d = 0.5, n = as.numeric(c3$n), power = as.numeric(c3$power), sig.level = 0.05),
  list(id = "p2_power", fn = "pwr.2p.test", type = "two.sample", h = 0.3, n = as.numeric(c4$n), power = as.numeric(c4$power), sig.level = 0.05),
  list(id = "p2_es_h_n", fn = "pwr.2p.test", type = "two.sample", p1 = 0.65, p2 = 0.45, h = as.numeric(h5), n = as.numeric(c5$n), power = as.numeric(c5$power), sig.level = 0.05),
  list(id = "p1_n", fn = "pwr.p.test", type = "one.sample", h = 0.2, n = as.numeric(c6$n), power = as.numeric(c6$power), sig.level = 0.05)
)

payload <- list(
  pwr_version = as.character(packageVersion("pwr")),
  R_version = R.version.string,
  cases = cases
)

write_json(
  payload,
  file.path(out_dir, "results.json"),
  digits = 15,
  auto_unbox = TRUE,
  pretty = TRUE
)
