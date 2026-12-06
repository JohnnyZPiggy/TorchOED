# R bridge

The R package in `r/torchoed` (Version `0.0.1`, Imports `reticulate`) provides thin data frame wrappers for the `torchoed-mcp` tools in the user's Python environment (#1037, #1135).

## Install

Install the Python packages into the environment pointed to by `RETICULATE_PYTHON`, then install the R package (requires `reticulate`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install . ./studio ./torchoed-mcp
R CMD INSTALL r/torchoed
```

## Functions

| Signature | Purpose |
| --- | --- |
| `toe_generate(levels, model, n, criterion = "D", seed = 0L)` | Generate a design; returns a data frame (`x1`..`xk`) with one-based integer `ids` and numeric scalar certificate attributes. |
| `toe_evaluate(runs, model)` | Evaluate coded design rows under a `linear` or `quadratic` model. |
| `toe_compare(levels, model, designs, criterion = "D", seed = 0L)` | Compare run counts or Python candidate ID vectors under `D`, `A`, or `I`. |
| `toe_fit(runs, y, model)` | Fit a `linear` or `quadratic` model to coded `runs` and response vector `y`. |
| `toe_profile(runs, y, model, factor, at, grid)` | Profile predictions across `grid` for `factor` (zero-based Python index) with other factors fixed `at`. |
| `toe_studio(endpoint, body)` | Call a Studio HTTP API endpoint (`generate`, `evaluate`, `compare`, `export`, `import`, `fit`, or `profile`) with a named list `body`. |

Note: `factor` in `toe_profile` uses Python's zero-based indexing, while `toe_generate` returns one-based integer `ids`.

## Example

```r
library(torchoed)

runs <- toe_generate(c(3L, 3L), "quadratic", 9L, seed = 0L)
eval_res <- toe_evaluate(runs, "quadratic")

path <- file.path(dirname(reticulate::import("torchoed_studio")$`__file__`), "static", "replay.json")
entries <- jsonlite::read_json(path, simplifyVector = FALSE)
key <- names(entries)[[1L]]
studio_res <- toe_studio(sub(".* /api/", "", key), entries[[key]]$request)
```

## Validation

CI (`.github/workflows/r-bridge.yml`) runs the `testthat` suite under strict `R CMD check`, comparing every wrapper with the direct Python call and replaying the 14 published Studio steps to `1e-10` (#1037, #1135).
