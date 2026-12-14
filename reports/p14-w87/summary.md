# P14 W86–W87 frozen BANKING77 / SmolLM2-135M data-selection benchmark

## Environment and command

Command: `python benchmarks/p14/run.py` (run with throwaway D: venv sharing `.venv` CPU Torch plus `transformers`/`datasets`/`numpy`/`psutil`; no `pyproject.toml` changes).

- **CPU / Threads:** AMD Ryzen 7 4800H (`AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`), `4` Torch threads
- **OS:** `Windows-11-10.0.26300-SP0`
- **Python / Torch:** Python `3.14.6`, Torch `2.15.0+cpu`
- **Transformers / Datasets:** `transformers 5.27.1`, `datasets 5.2.0`
- **Main SHA:** `bfd5bf64597e6cecfd411ce8f832424106caced8`
- **Total wall time:** `795.97 s` (including `756.27 s` one-time feature extraction and `0.42 s` float64 SVD; excluding model download)

## Protocol details fixed here

- Split indices from `benchmarks/p14/cases.py` (`SEED = 1487`, integrity check PASS) are sorted in ascending row order for canonical indexing (`pool`: 9,003; `validation`: 1,000; `held_out`: 3,080).
- Tokenizer uses `pad_token = eos_token`, right-padding, `max_length = 32`, `truncation = True`; features $h \in \mathbb{R}^{576}$ are the float32 final-norm hidden states at the last non-pad token (`model.model(...)`, `eval()`).
- Trainable head: $z = (W_{\text{lm}}[\text{100:177}] + B A) h$ with $A \in \mathbb{R}^{4\times 576} \sim \mathcal{N}(0, 1/576)$, $B \in \mathbb{R}^{77\times 4} = 0$, cross-entropy loss over the 77 label logits, AdamW (`lr = 1e-3`, batch size 8, 1 epoch, at most 250 steps, shuffled with the same seed).

## Step-2 feature hashes (raw float32 little-endian bytes)

| Split | Shape | SHA-256 (f32 LE) |
|---|---|---|
| `pool` | `(9003, 576)` | `1d37afe324b0b85e9e829b5467c8ffffd092bbb9ad9746984859ad2b8f85ddbb` |
| `validation` | `(1000, 576)` | `522d21cec2934699f9ea0bd8a981d6a4910c65df6349aeb5c9bd033df71544bb` |
| `held_out` | `(3080, 576)` | `91101fe80fbb87d28ecef8050bfc65a481494f6a910c453682df2254541e1a7f` |

Feature extraction wall time: `756.27 s` (`pool`: 511.6 s, `validation`: 63.4 s, `held_out`: 181.3 s).

## Results (3 seeds `{0, 1, 2}`, mean ± sample std)

| Method | $k$ | Steps | Held-out acc (mean ± std) | Val acc (mean ± std) | $\Psi(S) = \log\det(I + X_S^\top X_S)$ | Selection (s) | Training (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 500 | 63 | `0.0113 ± 0.0041` | `0.0103 ± 0.0040` | `29.047 ± 0.206` | `0.000` | `0.044` | `1578.0` |
| `diversity` | 500 | 63 | `0.0110 ± 0.0023` | `0.0090 ± 0.0026` | `55.819` | `1.595` | `0.048` | `1578.0` |
| `gradient` | 500 | 63 | `0.0085 ± 0.0007` | `0.0080 ± 0.0010` | `17.510` | `0.041` | `0.041` | `1578.0` |
| `logdet` | 500 | 63 | `0.0102 ± 0.0013` | `0.0077 ± 0.0012` | `59.602` | `3.223` | `0.051` | `1578.0` |
| `random` | 2000 | 250 | `0.0129 ± 0.0026` | `0.0123 ± 0.0065` | `67.969 ± 0.365` | `0.000` | `0.233` | `1578.0` |
| `diversity` | 2000 | 250 | `0.0117 ± 0.0014` | `0.0120 ± 0.0017` | `96.957` | `5.095` | `0.251` | `1578.0` |
| `gradient` | 2000 | 250 | `0.0136 ± 0.0026` | `0.0137 ± 0.0047` | `45.492` | `0.029` | `0.220` | `1578.0` |
| `logdet` | 2000 | 250 | `0.0107 ± 0.0006` | `0.0110 ± 0.0040` | `100.808` | `4.078` | `0.203` | `1578.0` |

### Reference rows

| Reference | $k$ | Steps | Held-out acc (mean ± std) | Val acc (mean ± std) | $\Psi(S)$ | Training (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot` ($B = 0$, no training) | 0 | 0 | `0.0088` | `0.0080` | `0.000` | `0.000` | `1578.0` |
| `full_pool` (all 9,003; 250-step cap applied) | 9003 | 250 | `0.0140 ± 0.0028` | `0.0113 ± 0.0023` | `137.354` | `0.247` | `1578.0` |

## Factual ranking by subset size

- At $k = 500$, mean held-out accuracy ranks `random` (`0.0113`) > `diversity` (`0.0110`) > `logdet` (`0.0102`) > `gradient` (`0.0085`), while $\Psi(S)$ ranks `logdet` (`59.602`) > `diversity` (`55.819`) > `random` (`29.047`) > `gradient` (`17.510`).
- At $k = 2000$, mean held-out accuracy ranks `gradient` (`0.0136`) > `random` (`0.0129`) > `diversity` (`0.0117`) > `logdet` (`0.0107`), while $\Psi(S)$ ranks `logdet` (`100.808`) > `diversity` (`96.957`) > `random` (`67.969`) > `gradient` (`45.492`).

## Note (Architect, 2026-12-14)

Every accuracy above, including `full_pool`, is within noise of chance (1/77 = 0.0130): the protocol-v1 head does not learn, so the rankings carry no information. Protocol v2 (linear-probe head, same data, features and selectors) is reported in `reports/p14-w87-v2/summary.md`.
