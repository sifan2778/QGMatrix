suppressPackageStartupMessages({
  library(AGHmatrix)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name) {
  idx <- match(name, args)
  if (is.na(idx) || idx == length(args)) stop(paste("missing", name))
  args[[idx + 1]]
}

matrix_name <- get_arg("--matrix")
label <- get_arg("--label")
data_base <- get_arg("--data-base")
legacy_results <- get_arg("--legacy-results")
prepared_dir <- get_arg("--prepared-dir")

label_dir <- file.path(data_base, label)
simer_dirs <- list.dirs(label_dir, recursive = FALSE, full.names = TRUE)
simer_dirs <- simer_dirs[grepl("Simer_Data_plink", basename(simer_dirs), fixed = TRUE)]
if (length(simer_dirs) != 1) stop("expected one SIMER directory")
prefix <- file.path(simer_dirs[[1]], "replication1", label)

t0 <- proc.time()[["elapsed"]]
if (matrix_name == "A") {
  ped <- fread(paste0(prefix, ".ped"), header = TRUE)
  setnames(ped, names(ped)[1:3], c("ID", "Sire", "Dam"))
  K <- Amatrix(ped[, 1:3])
} else if (matrix_name == "G" || matrix_name == "DG") {
  geno_csv <- file.path(legacy_results, paste0(label, "_geno.csv"))
  M <- as.matrix(fread(geno_csv, header = FALSE))
  rownames(M) <- paste0("ID_", seq_len(nrow(M)))
  method <- if (matrix_name == "G") "VanRaden" else "Vitezica"
  K <- Gmatrix(M, method = method)
} else if (matrix_name == "H") {
  A <- as.matrix(fread(file.path(prepared_dir, paste0(label, "_A.csv")), header = FALSE))
  G <- as.matrix(fread(file.path(prepared_dir, paste0(label, "_G.csv")), header = FALSE))
  ids_A <- readLines(file.path(prepared_dir, paste0(label, "_ids_A.txt")))
  ids_G <- readLines(file.path(prepared_dir, paste0(label, "_ids_G.txt")))
  n_A <- length(ids_A)
  n_G <- length(ids_G)
  dimnames(A) <- list(ids_A, ids_A)
  dimnames(G) <- list(ids_G, ids_G)
  K <- Hmatrix(A = A, G = G, method = "Martini", tau = 1, omega = 1)
} else {
  stop(paste("unsupported matrix", matrix_name))
}

elapsed <- proc.time()[["elapsed"]] - t0
checksum <- K[1, 1] + K[nrow(K), ncol(K)] + mean(diag(K))
cat(sprintf(
  "RESULT software=AGHmatrix matrix=%s label=%s nrow=%d ncol=%d elapsed_internal_s=%.6f checksum=%.12g\n",
  matrix_name, label, nrow(K), ncol(K), elapsed, checksum
))
