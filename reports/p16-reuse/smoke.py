"""Exact discrete causal-graph EIG smoke and hidden-confounder check (P16 entry, #1872)."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math

import torch

GRAPHS = ("empty", "1->2", "2->1")
OUTCOMES = ((0, 0), (0, 1), (1, 0), (1, 1))


def unit_law(graph: str, intervention: str) -> dict[tuple[int, int], Fraction]:
    half, q1, q3 = Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)
    if intervention == "obs":
        if graph == "empty":
            return {o: Fraction(1, 4) for o in OUTCOMES}
        if graph == "1->2":
            return {(x1, x2): half * (q3 if x2 == x1 else q1) for x1, x2 in OUTCOMES}
        return {(x1, x2): half * (q3 if x1 == x2 else q1) for x1, x2 in OUTCOMES}
    if intervention == "do(X1=1)":
        p_x2_1 = q3 if graph == "1->2" else half
        return {(1, 1): p_x2_1, (1, 0): 1 - p_x2_1}
    if intervention == "do(X2=1)":
        p_x1_1 = q3 if graph == "2->1" else half
        return {(1, 1): p_x1_1, (0, 1): 1 - p_x1_1}
    raise ValueError(intervention)


def mutual_info(intervention: str, n_units: int) -> tuple[float, float]:
    prior = Fraction(1, 3)
    laws = {g: unit_law(g, intervention) for g in GRAPHS}
    support = list(laws["empty"].keys())
    h_g = math.log(3.0)
    mi_direct = 0.0
    eh_post = 0.0
    for seq in itertools.product(support, repeat=n_units):
        joint = {}
        for g in GRAPHS:
            p = prior
            for y in seq:
                p *= laws[g][y]
            joint[g] = p
        p_d = sum(joint.values(), Fraction(0))
        if p_d == 0:
            continue
        p_d_f = float(p_d)
        h_post = 0.0
        for g, p_gd in joint.items():
            if p_gd == 0:
                continue
            p_gd_f = float(p_gd)
            post_f = float(p_gd / p_d)
            mi_direct += p_gd_f * math.log(post_f / float(prior))
            h_post -= post_f * math.log(post_f)
        eh_post += p_d_f * h_post
    h_diff = h_g - eh_post
    assert abs(mi_direct - h_diff) < 1e-14
    return mi_direct, h_diff


def main() -> None:
    obs_12, obs_21 = unit_law("1->2", "obs"), unit_law("2->1", "obs")
    assert obs_12 == obs_21, "Connected graphs must share the exact observational law"
    for y in OUTCOMES:
        p12, p21 = obs_12[y], obs_21[y]
        p_tot = Fraction(1, 3) * (unit_law("empty", "obs")[y] + p12 + p21)
        assert (Fraction(1, 3) * p12 / p_tot) == (Fraction(1, 3) * p21 / p_tot)
    print("Observational equivalence & equal posteriors at obs (n=1): PASS")

    for iv in ("obs", "do(X1=1)", "do(X2=1)"):
        for n in (1, 2):
            mi, h_diff = mutual_info(iv, n)
            print(f"{iv:8s} n={n}: I(G;D)={mi:.12f}  H(G)-E[H(G|D)]={h_diff:.12f}  diff={abs(mi - h_diff):.2e}")

    # Hidden-confounder bivariate check: X1 = U + e1, X2 = w X1 + U + e2
    w, var_u, s1_sq, s2_sq = 1.5, 1.0, 1.0, 0.5
    obs_slope_exact = w + var_u / (var_u + s1_sq)
    gen = torch.Generator().manual_seed(1872)
    n_mc = 200_000
    u = torch.randn(n_mc, generator=gen, dtype=torch.float64) * math.sqrt(var_u)
    e1 = torch.randn(n_mc, generator=gen, dtype=torch.float64) * math.sqrt(s1_sq)
    e2 = torch.randn(n_mc, generator=gen, dtype=torch.float64) * math.sqrt(s2_sq)
    x1 = u + e1
    x2 = w * x1 + u + e2
    obs_slope_mc = float(((x1 * x2).mean() / (x1 * x1).mean()).item())
    x1_do = torch.randn(n_mc, generator=gen, dtype=torch.float64)
    x2_do = w * x1_do + u + e2
    do_slope_mc = float(((x1_do * x2_do).mean() / (x1_do * x1_do).mean()).item())
    assert abs(obs_slope_mc - obs_slope_exact) < 0.02
    assert abs(do_slope_mc - w) < 0.02
    print(f"Confounder check (w={w}, Var(U)={var_u}, s1^2={s1_sq}): obs_exact={obs_slope_exact:.4f} (MC {obs_slope_mc:.4f}), do_exact={w:.4f} (MC {do_slope_mc:.4f})")


if __name__ == "__main__":
    main()
