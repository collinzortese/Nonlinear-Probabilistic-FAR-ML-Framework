#!/usr/bin/env Rscript

# File-exchange template for a future FAR(1) cross-check.
# Input CSV columns: period, score_1..score_K
# Output CSV columns: origin_period, target_period, score_1..score_K
#
# The Python runner intentionally owns split construction and evaluation.
# This script should receive an already materialized, leakage-safe score file.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("usage: far1_scores.R input_scores.csv output_forecasts.csv")
}

input_path <- args[[1]]
output_path <- args[[2]]
scores <- read.csv(input_path, check.names = FALSE)
if (!"period" %in% names(scores)) {
  stop("input must contain a 'period' column")
}

score_columns <- setdiff(names(scores), "period")
if (length(score_columns) < 1) {
  stop("input must contain at least one score column")
}

# Placeholder interface check. Replace with the selected R package estimator
# and preserve the output schema expected by the file-exchange adapter.
if (nrow(scores) < 2) {
  stop("at least two score rows are required")
}

forecast <- scores[nrow(scores), score_columns, drop = FALSE]
output <- data.frame(
  origin_period = scores$period[[nrow(scores) - 1]],
  target_period = "next",
  forecast,
  check.names = FALSE
)
write.csv(output, output_path, row.names = FALSE)
