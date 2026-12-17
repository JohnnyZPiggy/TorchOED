"""Phase S RQ2 / P16 §288 Bhattacharyya-surrogate counterexample run (#2035)."""
from __future__ import annotations

import json, math, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from torchoed.causal_budget import discrete_graph_information

ROOT, DT = Path(__file__).resolve().parent, torch.float64
MENU = ("obs", "do(Y)", "do(X)")


def _make_tables(px: float, py: float, qy: float, qx: float,
                 cpt0: list[float], cpt1: list[float]) -> list[list[torch.Tensor]]:
    # Node order (X, Y, Z), index 4*x + 2*y + z.
    p_t = [(px, py), (px, qy), (qx, py)]
    tables = []
    for k in range(2):
        row = []
        for ex, ey in p_t:
            p = torch.empty(8, dtype=DT)
            for x in (0, 1):
                wx = ex if x else 1.0 - ex
                for y in (0, 1):
                    wy = ey if y else 1.0 - ey
                    pz = cpt0[x] if k == 0 else cpt1[2 * x + y]
                    p[4 * x + 2 * y] = wx * wy * (1.0 - pz)
                    p[4 * x + 2 * y + 1] = wx * wy * pz
            row.append(p)
        tables.append(row)
    return tables


def _surrogate_objective(tables: list[list[torch.Tensor]], prior: torch.Tensor):
    K, M = len(tables), len(tables[0])
    b_t = torch.zeros((K, K, M), dtype=DT)
    for t in range(M):
        P = torch.stack([tables[k][t] for k in range(K)], dim=0).sqrt()
        b_t[:, :, t] = -(P @ P.T).clamp(1e-300, 1.0).log()
    log_pi = prior.log()
    def _eval(n: torch.Tensor) -> tuple[float, torch.Tensor]:
        z = -torch.einsum("klt,t->kl", b_t, n) + log_pi[None, :]
        return -(prior * torch.logsumexp(z, dim=1)).sum().item(), torch.einsum("k,kl,klt->t", prior, torch.softmax(z, dim=1), b_t)
    return _eval


def _allocs(N: int) -> list[tuple[int, int, int]]:
    return [(n0, n1, N - n0 - n1) for n0 in range(N + 1) for n1 in range(N - n0 + 1)]


def _eval_instance(tables: list[list[torch.Tensor]], Ns: range, prior: torch.Tensor) -> list[dict]:
    obj = _surrogate_objective(tables, prior)
    rho_min = min(float((tables[0][t].sqrt() * tables[1][t].sqrt()).sum()) for t in range(3))
    out = []
    for N in Ns:
        allocs = _allocs(N)
        Ls = {a: obj(torch.tensor(a, dtype=DT))[0] for a in allocs}
        Is = {a: float(discrete_graph_information(tables, prior, torch.tensor(a))) for a in allocs}
        max_L, max_I = max(Ls.values()), max(Is.values())
        n_L = [a for a in allocs if Ls[a] >= max_L - 1e-12]
        n_star = [a for a in allocs if Is[a] >= max_I - 1e-12]
        I_nL = min(Is[a] for a in n_L)
        ratio = I_nL / max_I if max_I > 0 else 1.0
        bound = math.log(2.0) - 2.0 * math.log(1.0 + rho_min ** N)
        out.append(dict(N=N, rho_min=rho_min, n_L=[list(a) for a in n_L], n_star=[list(a) for a in n_star],
                        I_nL=I_nL, I_star=max_I, ratio=ratio, bound=bound,
                        bound_violation=bool(I_nL < bound - 1e-12)))
    return out


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    prior = torch.tensor([0.5, 0.5], dtype=DT)
    f1_tables = _make_tables(0.0, 0.0, 9.0 / 20.0, 99.0 / 100.0, [0.0, 0.1], [0.0, 1.0, 0.9, 0.9])
    f1_rows = _eval_instance(f1_tables, range(1, 7), prior)

    g = torch.Generator().manual_seed(2030)
    f2_records = []
    for idx in range(200):
        px, py = (0.01 * torch.rand(2, generator=g, dtype=DT)).tolist()
        u = (torch.rand(8, generator=g, dtype=DT) * 0.02 - 0.01).tolist()
        cpt0 = [min(1.0, max(0.0, v + d)) for v, d in zip([0.0, 0.1], u[0:2])]
        cpt1 = [min(1.0, max(0.0, v + d)) for v, d in zip([0.0, 1.0, 0.9, 0.9], u[2:6])]
        qy, qx = 9.0 / 20.0 + u[6], 99.0 / 100.0 + u[7]
        rows = _eval_instance(_make_tables(px, py, qy, qx, cpt0, cpt1), range(1, 5), prior)
        f2_records.append(dict(instance=idx, rows=rows))

    f2_summary = []
    for N in range(1, 5):
        rs = [rec["rows"][N - 1]["ratio"] for rec in f2_records]
        vs = sum(rec["rows"][N - 1]["bound_violation"] for rec in f2_records)
        f2_summary.append(dict(N=N, frac_lt_09=sum(r < 0.9 for r in rs) / len(rs),
                               min_ratio=min(rs), mean_ratio=sum(rs) / len(rs), bound_violations=vs))

    r1 = f1_rows[0]
    p1_hit = abs(r1["ratio"] - 0.8560107017) <= 1e-9 and r1["n_L"] == [[0, 1, 0]] and r1["n_star"] == [[0, 0, 1]]
    p2_hit = f1_rows[5]["ratio"] >= 0.9
    total_viol = sum(r["bound_violation"] for r in f1_rows) + sum(s["bound_violations"] for s in f2_summary)
    p3_hit = total_viol == 0

    res = dict(
        cpu=platform.processor() or platform.machine(), python=platform.python_version(),
        torch=torch.__version__, library_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        argv=sys.argv, seed=2030, wall_s=round(time.perf_counter() - t0, 3),
        f1_discrete_graph_information_exception=None,
        predictions=dict(P1="HIT" if p1_hit else "MISS", P2="HIT" if p2_hit else "MISS", P3="HIT" if p3_hit else "MISS"),
        total_bound_violations=total_viol, f1=f1_rows, f2_summary=f2_summary, f2=f2_records,
    )
    (ROOT / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(wall_s=res["wall_s"], predictions=res["predictions"],
                          f1=f1_rows, f2_summary=f2_summary), indent=2))


if __name__ == "__main__":
    main()
