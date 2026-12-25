# Pre-registered Predictions — Second Frozen Backbone RQ1 (#2305)

- **Backbone:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0)
- **Pinned Hugging Face revision SHA:** `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Pooling:** attention-mask mean pooling of `last_hidden_state`, float32, no L2 normalisation (`MAX_SEQ_LEN = 32`).
- **Datasets:** BANKING77 (`PolyAI/banking77`) and LexGLUE LEDGAR (`coastalcph/lex_glue`, config `ledgar`).

## Pre-registered predictions

- **P1:** in ≥ 3 of the 4 cells (BANKING77, LEDGAR × k ∈ {500, 2 000}), `logdet` held-out accuracy < the mean of 5 `random` seeds − 2 pp.
- **P2:** in ≥ 3 of the 4 cells, the `logdet` D4 leverage ratio is ≥ 1.5 or the D3 norm ratio is ≥ 1.2.
- **P3 (warning rule, unchanged from #2284):** in each cell (selector ∈ {`logdet`, `diversity`} × k × dataset), "D3 ≥ 1.2 or D4 ≥ 1.5" predicts "accuracy < random mean − 2 pp". Score the hits out of 8.
