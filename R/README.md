# Optional R Benchmarks

R remains an optional cross-check layer for mature functional-data packages such as `ftsa`, `far`, `fda` and `refund`. The Python pipeline writes score matrices and forecast targets as CSV so R can run independently without an `rpy2` dependency.

Suggested environment:

```r
install.packages("renv")
renv::init()
install.packages(c("ftsa", "far", "fda", "refund", "jsonlite"))
renv::snapshot()
```

Commit the resulting `renv.lock` once the R benchmark implementation is finalized. `benchmarks/far1_scores.R` is a deliberately small file-exchange template, not a replacement for the Python evaluation harness.
