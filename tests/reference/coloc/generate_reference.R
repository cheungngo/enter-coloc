#!/usr/bin/env Rscript
# Generates reference JSON outputs from official R coloc::coloc.abf when R + coloc are installed.
suppressPackageStartupMessages({
  library(coloc)
  library(jsonlite)
})

d1 <- list(
  beta = c(0.35, 0.02, -0.01, 0.00, 0.03),
  varbeta = rep(0.05^2, 5),
  snp = paste0("rs", 1:5),
  type = "quant",
  sdY = 1
)
d2 <- list(
  beta = c(0.30, -0.01, 0.01, 0.02, -0.02),
  varbeta = rep(0.05^2, 5),
  snp = paste0("rs", 1:5),
  type = "quant",
  sdY = 1
)

res <- coloc.abf(d1, d2, p1 = 1e-4, p2 = 1e-4, p12 = 1e-5)
cat(toJSON(as.list(res$summary), auto_unbox = TRUE, pretty = TRUE), "\n")
