# Phase S RQ1 — Row-Normalized `logdet_unit` Pre-Registered Predictions (#2285)

Frozen **before** any script execution or evaluation of `logdet_unit`.

## Protocol

- **Datasets:** BANKING77 (`77` classes), CLINC150 (`150` in-scope classes), DBpedia-14 (`14` topic classes), using the existing cached SmolLM2-135M (`HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2`) features from #2024 and #2273 (no new extraction).
- **Selectors:** existing `random` (5 seeds `0..4`), `logdet`, `diversity`, plus one new selector `logdet_unit`: the exact same `torchoed.select_subset(..., k, ridge=1.0, criterion="D")` call as `logdet`, run on row-normalized selector features `X_svd / X_svd.norm(dim=1, keepdim=True)` (where `X_svd` is the 64-dim SVD projection of centered unit-norm `h_pool` defined in `benchmarks/p14/rq1.py`).
- **Probe & diagnostics:** linear probe trained on the raw standardized features `z_pool` of the selected rows, with the same validation-selected `alpha` grid `(1e-4, 1e-3, 1e-2, 1e-1)`, `k ∈ {500, 2000}`, and D1–D4 diagnostics computed on raw standardized features `z_pool` as defined in `benchmarks/p14/rq1.py`.

## Pre-registered Predictions (word for word from #2285)

- **P1:** in ≥ 4 of the 6 cells (BANKING77, CLINC150, DBpedia-14 × k ∈ {500, 2 000}), `logdet_unit` held-out accuracy ≥ the mean of 5 `random` seeds − 2 pp.
- **P2:** in all 6 cells, `logdet_unit` accuracy > `logdet` accuracy.
- **P3:** in all 6 cells, the `logdet_unit` D3 norm ratio (computed on raw features, as D3 is defined in `rq1.py`) is < 1.2.
