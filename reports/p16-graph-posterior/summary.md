# P16 Graph Posterior with Unknown Weights on C1–C3 and Nonlinear C5 (#2000)

- **Base SHA:** `7723c2b010e3e975422301053bf98e2b9b9ec531` (PR #2018, §284 `graph_posterior`, `tau = 1.0`, uniform prior)
- **Command:** `python reports/p16-graph-posterior/run.py` (`43.603 s`, 1 thread, seeds `0–99` paired CRN, AMD Ryzen 7 4800H, Python `3.14.6`, PyTorch `2.15.0+cpu`)

| Case (MEC) | `n` | `phi` | `observational` mass (MAP / MEC) | `balanced` mass (MAP / MEC / z) | `random` mass (MAP / MEC / z) |
|---|---:|---|---|---|---|
| P16-C1 (1) | 50 | `identity` | `0.8254 ± 0.0093` (0.99 / 0.8254) | `0.8335 ± 0.0121` (0.97 / 0.8335 / +0.721) | `0.8409 ± 0.0107` (0.98 / 0.8409 / +1.165) |
| P16-C2 (1) | 200 | `identity` | `0.7489 ± 0.0159` (0.96 / 0.7489) | `0.7908 ± 0.0122` (0.97 / 0.7908 / +3.600) | `0.7630 ± 0.0160` (0.94 / 0.7630 / +1.284) |
| P16-C3 (3) | 100 | `identity` | `0.8606 ± 0.0113` (0.97 / 0.8777) | `0.8539 ± 0.0142` (0.97 / 0.8634 / -0.917) | `0.8464 ± 0.0131` (0.95 / 0.8605 / -1.650) |
| P16-C5 (3) | 100 | `tanh` | `0.4845 ± 0.0181` (0.75 / 0.6371) | `0.5429 ± 0.0150` (0.84 / 0.5787 / +3.987) | `0.5292 ± 0.0161` (0.79 / 0.5817 / +3.020) |
| P16-C5 (3) | 100 | `identity` | `0.5882 ± 0.0194` (0.83 / 0.7275) | `0.6268 ± 0.0181` (0.88 / 0.6921 / +2.127) | `0.6128 ± 0.0203` (0.82 / 0.6742 / +1.367) |

- **Interventions vs observational (≥ 2 SE paired z at `n = budget_n`):** `balanced` beats `observational` on P16-C2 (`z = +3.600`) and P16-C5 (`z = +3.987` for `tanh`, `+2.127` for misspecified `identity`); `random` beats `observational` only on P16-C5 `tanh` (`z = +3.020`). Neither beats `observational` by ≥ 2 SE on P16-C1 (`+0.721`, `+1.165`), and both lose to `observational` on P16-C3 (`-0.917`, `-1.650`, where the isotropic prior already breaks Markov equivalence on observational data while interventions discard targeted rows).
- **C5 `tanh` vs misspecified `identity`:** Surprisingly, misspecified `phi="identity"` yields higher mean true-graph mass and MAP rate than exact `phi="tanh"` under all three policies at `n = 100` (`0.5882–0.6268` vs `0.4845–0.5429`), while `tanh` shows the stronger relative intervention gain (`+3.987` vs `+2.127`).
- **Held-out safeguard:** P16-C4 and P16-C6 are held-out and were not loaded or run. Full `n ∈ {budget_n//4, budget_n//2, budget_n}` rows are in `results.json`.
