# Quantum measurement design

TorchOED provides simulator-only quantum state parameterisations, classical POVM Fisher matrices, the symmetric logarithmic derivative (SLD) quantum bound, and certified measurement-setting allocation in `torchoed.quantum`.

## States, settings, Fisher matrices, and the quantum bound

Given a density matrix $\rho(\theta)$ and its derivatives $\partial_a \rho$ over a finite set of measurement settings $s$ with POVM effects $\{E_{s,o}\}$, each setting yields outcome probabilities $p_{s,o} = \operatorname{Re}\operatorname{tr}(E_{s,o}\rho)$ and classical Fisher matrix $F_s(\theta)$. For any allocation $\xi \in \Delta_S$, the combined classical information $M(\xi) = \sum_s \xi_s F_s$ satisfies the SLD quantum Cramér–Rao bound $M(\xi) \preceq J(\theta)$, so $\operatorname{tr}(M(\xi)^{-1}) \ge \operatorname{tr}(J(\theta)^{-1})$.

## Functions (`torchoed.quantum`)

| Function | Question | Certificate | Gate |
|---|---|---|---|
| `pauli_state(theta, n_qubits=1)` | Density matrix $\rho(\theta)$ and derivatives $\partial_a\rho$ | Exact float64/complex128 Pauli expansion | §269 |
| `pauli_settings(n_qubits=1)` | $3^n$ local Pauli projective POVM effects | Exact PSD effects summing to $I$ | §269 |
| `apply_channel(rho, drho, kraus)` | Apply CPTP noise channel to $(\rho, \partial\rho)$ | Checks $\sum K_r^\dagger K_r = I$ | §270 |
| `povm_fisher(rho, drho, effects, *, confusion=None)` | Outcome probabilities and classical Fisher matrices $F_s$ | Exact float64 §269 (a) / §270 (c) formula | §269, §270 |
| `sld_fisher(rho, drho)` | SLD quantum Fisher matrix $J(\theta)$ | Exact float64 eigendecomposition §269 (c) | §269 |
| `measurement_allocation(fishers, criterion="D", ...)` | Optimal D- or A-allocation at a fixed state | Efficiency bound $1 / \max_s \psi_s$ at every iterate | §269 |
| `robust_measurement_allocation(fishers, criterion="A", ...)` | Average- or worst-case allocation over scenarios | Two-term duality gap at every iterate | §270 |

## Example (§269 (e) qubit, SLD bound, and depolarizing + readout noise)

For the §269 (e) qubit state $r = (0.3, -0.2, 0.5)$ under Pauli settings $X, Y, Z$, we compute D- and A-optimal allocations, compare $\operatorname{tr}(F^{-1})$ against $\operatorname{tr}(J^{-1})$, and then add depolarizing noise ($p = 0.2$) with symmetric readout flip ($q = 0.05$):

```python
import math
import torch
from torchoed.quantum import apply_channel, measurement_allocation, pauli_settings, pauli_state, povm_fisher, sld_fisher

r = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
rho, drho = pauli_state(r, n_qubits=1)
effects = pauli_settings(n_qubits=1)
_, fishers = povm_fisher(rho, drho, effects)
J = sld_fisher(rho, drho)
tr_J_inv = float(torch.trace(torch.linalg.inv(J)))
res_d = measurement_allocation(fishers, criterion="D", tol=1e-10)
res_a = measurement_allocation(fishers, criterion="A", tol=1e-10)
print(f"Ideal D weights={[round(x, 4) for x in res_d['weights'].tolist()]}, eff={res_d['efficiency_bound']:.8f}")
print(f"Ideal A weights={[round(x, 4) for x in res_a['weights'].tolist()]}, tr(F^-1)={res_a['value']:.6f}, tr(J^-1)={tr_J_inv:.6f}")

p_dep, q_ro = 0.2, 0.05
pauli = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128)
kraus = torch.stack([math.sqrt(1 - 3 * p_dep / 4) * pauli[0]] + [math.sqrt(p_dep / 4) * pauli[i] for i in (1, 2, 3)])
conf = torch.tensor([[1.0 - q_ro, q_ro], [q_ro, 1.0 - q_ro]], dtype=torch.float64)
rho_n, drho_n = apply_channel(rho, drho, kraus)
_, fishers_n = povm_fisher(rho_n, drho_n, effects, confusion=conf)
res_an = measurement_allocation(fishers_n, criterion="A", tol=1e-10)
print(f"Noisy A weights={[round(x, 4) for x in res_an['weights'].tolist()]}, tr(F^-1)={res_an['value']:.6f}")
```

## Practical scope and caveats

- **Isotropic single-qubit prior (§270 (b)):** for one qubit with Pauli settings $X, Y, Z$ and an isotropic prior on $\|r\| \le R \le 1$, the **uniform allocation $(1/3, 1/3, 1/3)$ is already optimal** for both A and D (average and worst case). Non-uniform gains appear only for **strongly polarised states** or **unequal noise** across settings.
- **Small pilots are risky (§270 (d)):** two-stage plug-in rules converge asymptotically, but a small pilot can mis-estimate $r_i$ and inflate finite-shot variance compared to uniform allocation.
- **Simulator only:** `torchoed.quantum` evaluates finite-dimensional density-matrix models in float64/complex128; it does not connect to quantum hardware or certify finite-shot integer allocations.
