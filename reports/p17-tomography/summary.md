# P17 W99 — Simulated Single-Qubit and Two-Qubit Tomography (#1853)
- **Environment:** CPU `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, OS `Windows-11-10.0.26300-SP0`, Python `3.14.6`, Torch `2.15.0+cpu` · **Command:** `.venv\Scripts\python.exe examples/p17_tomography.py` · **Wall time:** `2.56 s` (`2000` reps/cell).
## Single-qubit tomography (`N · E‖r̂ − r‖²` ± SE; raw / projected; `tr F⁻¹`, `tr J⁻¹`, unphysical fraction)
| State | η | N | Uniform raw (proj) | Oracle A raw (proj) | Two-stage raw (proj) | tr F_U⁻¹ / tr F_A⁻¹ | tr J⁻¹ | Unphys U/A/2S | 2S > U (>2 SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r_a` | 0.0 | 300 | 8.157±0.147 (8.157) | 7.738±0.138 (7.738) | 7.928±0.150 (7.928) | 7.8600 / 7.8387 | 2.6200 | 0.000/0.000/0.000 | no (+1.1σ) |
| `r_a` | 0.0 | 3000 | 7.868±0.145 (7.868) | 7.878±0.145 (7.878) | 7.740±0.145 (7.740) | 7.8600 / 7.8387 | 2.6200 | 0.000/0.000/0.000 | no (+0.6σ) |
| `r_a` | 0.0 | 30000 | 7.850±0.148 (7.850) | 7.821±0.145 (7.821) | 7.910±0.146 (7.910) | 7.8600 / 7.8387 | 2.6200 | 0.000/0.000/0.000 | no (-0.3σ) |
| `r_a` | 0.1 | 300 | 10.079±0.179 (10.079) | 9.925±0.182 (9.925) | 10.137±0.187 (10.137) | 9.9711 / 9.9544 | 3.3237 | 0.000/0.000/0.000 | no (-0.2σ) |
| `r_a` | 0.1 | 3000 | 10.038±0.190 (10.038) | 10.212±0.185 (10.212) | 9.921±0.180 (9.921) | 9.9711 / 9.9544 | 3.3237 | 0.000/0.000/0.000 | no (+0.4σ) |
| `r_a` | 0.1 | 30000 | 9.985±0.179 (9.985) | 9.742±0.182 (9.742) | 9.718±0.178 (9.718) | 9.9711 / 9.9544 | 3.3237 | 0.000/0.000/0.000 | no (+1.1σ) |
| `r_b` | 0.0 | 300 | 6.316±0.133 (6.255) | 5.295±0.104 (5.174) | 5.632±0.120 (5.532) | 6.2925 / 5.3465 | 2.0975 | 0.111/0.365/0.277 | yes (3.8σ) |
| `r_b` | 0.0 | 3000 | 6.258±0.132 (6.258) | 5.133±0.100 (5.133) | 5.353±0.107 (5.353) | 6.2925 / 5.3465 | 2.0975 | 0.000/0.000/0.000 | yes (5.3σ) |
| `r_b` | 0.0 | 30000 | 6.414±0.144 (6.414) | 5.375±0.106 (5.375) | 5.152±0.102 (5.152) | 6.2925 / 5.3465 | 2.0975 | 0.000/0.000/0.000 | yes (7.2σ) |
| `r_b` | 0.1 | 300 | 8.334±0.170 (7.872) | 7.902±0.153 (7.203) | 8.169±0.156 (7.526) | 8.4036 / 7.8315 | 2.8012 | 0.283/0.345/0.298 | no (+0.7σ) |
| `r_b` | 0.1 | 3000 | 8.651±0.166 (8.650) | 7.998±0.152 (7.962) | 7.678±0.150 (7.650) | 8.4036 / 7.8315 | 2.8012 | 0.002/0.014/0.013 | yes (4.3σ) |
| `r_b` | 0.1 | 30000 | 8.367±0.171 (8.367) | 7.876±0.151 (7.876) | 7.787±0.149 (7.787) | 8.4036 / 7.8315 | 2.8012 | 0.000/0.000/0.000 | yes (2.6σ) |
## Two-qubit Werner state (`p = 0.8`, `N = 9000`, `tr J⁻¹ = 13.08`, `D` cert `0.999999997`, `A` cert `0.999999995`)
| Policy | Shots (XX,XY,XZ,YX,YY,YZ,ZX,ZY,ZZ) | tr M⁻¹ | Linear N·MSE ± SE | Fisher-scoring N·MSE ± SE | Fallbacks |
|---|---|---:|---:|---:|---:|
| `uniform` | `1000,1000,1000,1000,1000,1000,1000,1000,1000` | 78.1424 | 81.610 ± 0.728 | 77.847 ± 0.715 | 0 |
| `A_optimal` | `712,1144,1144,1144,712,1144,1144,1144,712` | 75.5327 | 78.851 ± 0.683 | 75.529 ± 0.676 | 2 |
- D-optimal `tr M⁻¹ = 83.4586` (vs uniform `78.1424`, A-optimal `75.5327`).
## Factual summary
For `r_a = (0.3, −0.2, 0.5)` the possible A-optimal gain over `uniform` is only 0.3 % (`7.8387` vs `7.8600` at `η = 0`, `9.9544` vs `9.9711` at `η = 0.1`), and `two_stage` does not beat `uniform` beyond 2 SE in any `r_a` cell (`−0.3σ` to `+1.1σ`).
For `r_b = (0, 0, 0.95)`, `two_stage` beats `uniform` beyond 2 SE in all three noise-free cells (`+3.8σ`, `+5.3σ`, `+7.2σ` raw; `+4.1σ`, `+5.3σ`, `+7.2σ` projected) and under depolarizing noise `η = 0.1` at `N = 3 000` (`+4.4σ`) and `N = 30 000` (`+2.6σ`), while at `η = 0.1, N = 300` the difference is within 2 SE (`+0.7σ` raw, `+1.6σ` projected).
At `N = 300` for `r_b`, 11–37 % of raw linear estimates fall outside the Bloch ball (`‖r̂‖ > 1`), and projection reduces finite-sample MSE.
On the two-qubit Werner state (`p = 0.8`, `N = 9 000`), one Fisher-scoring step brings simulated `N · MSE` into agreement with `tr M⁻¹` for both `uniform` (`77.85 ± 0.72` vs `78.14`, 0 fallbacks) and `A_optimal` (`75.53 ± 0.68` vs `75.53`, 2 fallbacks), while `tr J⁻¹ = 13.08` remains a strict lower bound on achievable local-Pauli variance.
All simulated densities pass PSD and trace checks and a second run reproduces `results.json` identically apart from `wall_seconds`.
