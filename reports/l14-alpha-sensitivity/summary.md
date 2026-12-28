# L14 P5 — Validation-Only Per-Method Alpha Sensitivity Check (k = 2000, #2403)

- **Git SHA (clean tree=True):** `ecd3d27de00867867b933305f1ee7b159af85836`
- **Environment:** AMD Ryzen 7 4800H (4 threads), Python 3.14.6, PyTorch 2.15.0+cpu
- **Runtime:** wall 1004.6 s, summed CPU 3840.8 s (cap <= 1800 s)
- **Protocol:** k = 2000, seeds = [0, 1, 2, 3, 4], alpha grid = [0.0001, 0.001, 0.01, 0.1] (validation-only selection per method and per random seed; ties -> larger alpha; no test-set tuning)
- **Pre-registered verdict:** **PASS** — 8/8 SmolLM2-135M cells remain negative (all 8 unchanged); 11/12 total cells unchanged (12/12 negative; 1 sign flip on MiniLM BANKING77 diversity: +0.19 pp under shared alpha -> -0.12 pp under per-method alpha).

| Case | random (5s mean +/- se) | Method | Val-selected alpha | Held-out acc | Gap vs random (pp) | Obs sign | Cutoff sign | Unchanged |
|---|---|---|---|---|---|---|---|---|
| `smollm2_banking77` | 0.7219 +/- 0.0034 | `logdet` | 0.0001 | 0.5240 | -19.79 | - | - | True |
| `smollm2_banking77` | 0.7219 +/- 0.0034 | `diversity` | 0.001 | 0.5890 | -13.29 | - | - | True |
| `smollm2_clinc150` | 0.7299 +/- 0.0027 | `logdet` | 0.0001 | 0.5731 | -15.68 | - | - | True |
| `smollm2_clinc150` | 0.7299 +/- 0.0027 | `diversity` | 0.0001 | 0.6691 | -6.08 | - | - | True |
| `smollm2_dbpedia14` | 0.7702 +/- 0.0013 | `logdet` | 0.01 | 0.7329 | -3.73 | - | - | True |
| `smollm2_dbpedia14` | 0.7702 +/- 0.0013 | `diversity` | 0.1 | 0.7407 | -2.95 | - | - | True |
| `smollm2_ledgar` | 0.4415 +/- 0.0028 | `logdet` | 0.01 | 0.3593 | -8.21 | - | - | True |
| `smollm2_ledgar` | 0.4415 +/- 0.0028 | `diversity` | 0.01 | 0.3667 | -7.48 | - | - | True |
| `minilm_banking77` | 0.8879 +/- 0.0023 | `logdet` | 0.01 | 0.8182 | -6.97 | - | - | True |
| `minilm_banking77` | 0.8879 +/- 0.0023 | `diversity` | 0.01 | 0.8867 | -0.12 | - | + | False |
| `minilm_ledgar` | 0.6536 +/- 0.0037 | `logdet` | 0.01 | 0.6369 | -1.68 | - | - | True |
| `minilm_ledgar` | 0.6536 +/- 0.0037 | `diversity` | 0.1 | 0.6162 | -3.74 | - | - | True |
