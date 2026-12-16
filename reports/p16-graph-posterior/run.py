"""P16 W95 graph posterior with unknown weights on P16-C1..C3 and nonlinear P16-C5 (#2000)."""
from __future__ import annotations

import json, math, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.p16.cases import cases as p16_cases
from torchoed.causal import graph_posterior

ROOT, DT = Path(__file__).resolve().parent, torch.float64
ALLOWED = ("P16-C1", "P16-C2", "P16-C3", "P16-C5")


def _markov_sig(adj: torch.Tensor) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int, int], ...]]:
    q = int(adj.shape[0])
    skel = adj | adj.T
    vstructs = tuple(
        (u, v, c)
        for c in range(q)
        for u in range(q)
        for v in range(u + 1, q)
        if bool(adj[c, u] and adj[c, v] and not skel[u, v])
    )
    return tuple(tuple(int(x) for x in row) for row in skel.tolist()), vstructs


def _sample_from_noise(
    B: torch.Tensor, sigma: torch.Tensor, order: list[int], targets: list[tuple[int, ...]],
    Z: torch.Tensor, phi_true: str,
) -> torch.Tensor:
    n, q = Z.shape
    X = torch.zeros((n, q), dtype=DT)
    is_tanh = phi_true == "tanh"
    for r, T in enumerate(targets):
        for j in order:
            if j in T:
                X[r, j] = Z[r, j]
            else:
                z_prev = torch.tanh(X[r]) if is_tanh else X[r]
                X[r, j] = (B[j] @ z_prev) + sigma[j] * Z[r, j]
    return X


def _mean_se(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(v / len(vals))


def _paired_z(a: list[float], b: list[float]) -> float:
    d = [x - y for x, y in zip(a, b)]
    m, se = _mean_se(d)
    return 0.0 if se == 0.0 else m / se


def run_case(case: dict, n_seeds: int = 100) -> dict:
    assert not case["held_out"] and case["id"] in ALLOWED
    cid, q, budget_n = case["id"], int(case["q"]), int(case["budget_n"])
    B, sigma, order = case["B"].to(DT), case["sigma"].to(DT), list(case["topological_order"])
    cands = torch.stack([c["adj"].bool() for c in case["candidates"]], dim=0)
    true_sig = _markov_sig(cands[0])
    mec_idx = [k for k in range(int(cands.shape[0])) if _markov_sig(cands[k]) == true_sig]
    menu = [()] + [(j,) for j in range(q)]
    phi_true = "tanh" if cid == "P16-C5" else "identity"
    eval_phis = ("tanh", "identity") if cid == "P16-C5" else ("identity",)
    ns = [budget_n // 4, budget_n // 2, budget_n]
    policies = ("observational", "balanced", "random")

    # Pre-generate common-random-number noise Z and random targets per seed.
    raw = {(phi_e, pol, n): {"mass": [], "map": [], "mec": []} for phi_e in eval_phis for pol in policies for n in ns}
    for seed in range(n_seeds):
        g_data = torch.Generator().manual_seed(seed)
        Z = torch.randn((budget_n, q), generator=g_data, dtype=DT)
        g_rand = torch.Generator().manual_seed(50_000 + seed)
        r_idx = torch.randint(0, len(menu), (budget_n,), generator=g_rand).tolist()
        pol_targets = {
            "observational": [()] * budget_n,
            "balanced": [menu[r % len(menu)] for r in range(budget_n)],
            "random": [menu[i] for i in r_idx],
        }
        for pol in policies:
            T_full = pol_targets[pol]
            X_full = _sample_from_noise(B, sigma, order, T_full, Z, phi_true)
            for phi_e in eval_phis:
                for n in ns:
                    post = graph_posterior(X_full[:n], T_full[:n], cands, sigma, tau=1.0, phi=phi_e)["posterior"]
                    raw[(phi_e, pol, n)]["mass"].append(float(post[0].item()))
                    raw[(phi_e, pol, n)]["map"].append(1.0 if int(torch.argmax(post).item()) == 0 else 0.0)
                    raw[(phi_e, pol, n)]["mec"].append(float(post[mec_idx].sum().item()))

    rows = []
    for phi_e in eval_phis:
        obs_full = raw[(phi_e, "observational", budget_n)]["mass"]
        for pol in policies:
            for n in ns:
                d = raw[(phi_e, pol, n)]
                mm, ms = _mean_se(d["mass"])
                mec_m, mec_s = _mean_se(d["mec"])
                row = {
                    "case": cid, "phi_true": phi_true, "phi_eval": phi_e, "policy": pol, "n": n,
                    "true_mass_mean": round(mm, 6), "true_mass_se": round(ms, 6),
                    "map_true_rate": round(sum(d["map"]) / n_seeds, 4),
                    "mec_mass_mean": round(mec_m, 6), "mec_mass_se": round(mec_s, 6),
                    "mec_count": len(mec_idx),
                }
                if n == budget_n and pol != "observational":
                    row["paired_z_vs_obs"] = round(_paired_z(d["mass"], obs_full), 3)
                rows.append(row)
    return {"case": cid, "q": q, "budget_n": budget_n, "phi_true": phi_true,
            "mec_count": len(mec_idx), "mec_indices": mec_idx, "rows": rows}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    selected = [c for c in p16_cases() if c["id"] in ALLOWED]
    results = [run_case(c, n_seeds=100) for c in selected]
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {
        "base_sha": sha, "cpu": platform.processor(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": 1, "seeds": "0-99",
        "command": "python reports/p16-graph-posterior/run.py",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "held_out_skipped": ["P16-C4", "P16-C6"],
    }
    out = {"meta": meta, "cases": results}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for c in results:
        print(f"=== {c['case']} (mec_count={c['mec_count']}, budget_n={c['budget_n']}) ===")
        for r in c["rows"]:
            if r["n"] == c["budget_n"]:
                z = r.get("paired_z_vs_obs", "-")
                print(f"  phi={r['phi_eval']:8s} pol={r['policy']:13s} mass={r['true_mass_mean']:.4f}+/-{r['true_mass_se']:.4f} map={r['map_true_rate']:.2f} mec={r['mec_mass_mean']:.4f} z={z}")
    print(f"Wall: {meta['wall_seconds']}s")


if __name__ == "__main__":
    main()
