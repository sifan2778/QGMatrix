#!/usr/bin/env Rscript
# Generate the ten simulated PLINK datasets used by the manuscript Part 3 benchmark.
# Reproduction requires simer 1.0.0. The fixed configuration order and single RNG
# stream reproduce the original design when the same simer/R versions are used.

suppressPackageStartupMessages(library(simer))

args <- commandArgs(trailingOnly = TRUE)
out_base <- if (length(args) >= 1) args[[1]] else Sys.getenv("HP_BENCH_DATA", "")
if (!nzchar(out_base)) {
  stop("Set HP_BENCH_DATA or pass the output directory as the first argument.")
}
base_seed <- as.integer(Sys.getenv("HP_SIM_SEED", "2026"))
if (is.na(base_seed)) stop("HP_SIM_SEED must be an integer.")

dir.create(out_base, showWarnings = FALSE, recursive = TRUE)
set.seed(base_seed)

configs <- data.frame(
  order = seq_len(10),
  label = c(
    "ind_stress_N1k_M20k", "ind_stress_N3k_M20k",
    "ind_stress_N5k_M20k", "ind_stress_N8k_M20k",
    "ind_stress_N10k_M20k", "snp_stress_N5k_M5k",
    "snp_stress_N5k_M10k", "snp_stress_N5k_M20k",
    "snp_stress_N5k_M50k", "snp_stress_N5k_M100k"
  ),
  n_ind = c(1000, 3000, 5000, 8000, 10000, 5000, 5000, 5000, 5000, 5000),
  n_snp = c(20000, 20000, 20000, 20000, 20000, 5000, 10000, 20000, 50000, 100000),
  stringsAsFactors = FALSE
)
configs$base_seed <- base_seed
configs$r_version <- paste(R.version$major, R.version$minor, sep = ".")
configs$simer_version <- as.character(packageVersion("simer"))
write.table(
  configs, file.path(out_base, "simulation_manifest.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

generate_dataset <- function(label, n_ind, n_snp) {
  out_dir <- file.path(out_base, label)
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  message(sprintf("[%s] individuals=%d, SNPs=%d", label, n_ind, n_snp))

  SP <- param.simer(out = label)
  SP$global$outpath <- out_dir
  SP$global$out.format <- "plink"
  SP$map$pop.marker <- n_snp
  SP$geno$pop.ind <- n_ind
  SP$pheno$pop.ind <- n_ind
  SP$reprod$pop.gen <- 1
  invisible(simer(SP))

  expected <- file.path(out_dir, paste0(n_ind, "_Simer_Data_plink"), "replication1")
  if (!dir.exists(expected)) {
    stop(sprintf("Expected simer output directory was not created: %s", expected))
  }
}

for (i in seq_len(nrow(configs))) {
  generate_dataset(configs$label[[i]], configs$n_ind[[i]], configs$n_snp[[i]])
}
message("Simulation completed: ", normalizePath(out_base))
