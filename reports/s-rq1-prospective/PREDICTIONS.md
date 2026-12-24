# Phase S RQ1 — Prospective Pre-Registered Predictions (#2258)

Frozen **before** any feature extraction, selection, or training on DBpedia-14.

## Dataset and Protocol

- **Dataset:** `fancyzhx/dbpedia_14` (default config `dbpedia_14`, 14 topic classes)
- **Revision SHA:** `9abd46cf7fc8b4c64290f26993c540b92aa145ac`
- **Card license:** `cc-by-sa-3.0` (CC BY-SA 3.0; verified on Hugging Face dataset card API)
- **Model:** `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
- **Text format:** `title + "\n" + content` (trimmed if `title` is empty)
- **Split seed:** `1487`
- **Splits** (index SHA-256 computed with `benchmarks/p14/cases.py:index_record`, sorted `<i8`):
  - `pool`: 15 000 rows from `train` (560 000 total) — `randperm(560000, seed=1487)[:15000]`, sha256 `5fab016130b9c4f272f2c4fd06df5bf5e975c5391430fe98d5c782bddfad4e6d`
  - `validation`: 1 000 rows from `test` (70 000 total) — `randperm(70000, seed=1487)[:1000]`, sha256 `9fe7726ea5754bee1a4513d011f9a37bf039e8a06a875c338661c6f6f97205c3`
  - `held_out`: 4 500 rows from `test` (70 000 total, disjoint from `validation`) — `randperm(70000, seed=1487)[1000:5500]`, sha256 `8af87a4e9ee72ec23fefa854cd8dae840d513571fcd938fe372970ae595f3d2a`
- **Protocol:** `benchmarks/p14/rq1.py` (`_eval_dataset`, `_train_linear_probe`, D1–D4 diagnostics, `alpha` selected on validation from `(1e-4, 1e-3, 1e-2, 1e-1)`), `k ∈ {500, 2000}`, 5 `random` seeds `(0, 1, 2, 3, 4)`, `MAX_SEQ_LEN = 32`, `SVD_DIM = 64`.

## Pre-registered Predictions (word for word from #2258)

- **P1:** at k = 500 and k = 2 000, `logdet` held-out accuracy < the mean of 5 `random` seeds.
- **P2:** at both k, the `logdet` D4 leverage ratio is ≥ 1.5 and the D3 norm ratio is ≥ 1.2.
- **P3 (warning rule):** in each cell (selector ∈ {`logdet`, `diversity`} × k), "D3 ≥ 1.2 or D4 ≥ 1.5" predicts "accuracy < random mean − 2 pp". Score hits out of 4.
