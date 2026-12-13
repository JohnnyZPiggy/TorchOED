"""Reproduce the verified §233 reference in float64."""
import json
import math
from pathlib import Path
import platform
import time

import torch
from torchoed import sampling_time_design

DT = torch.float64
NODES = torch.tensor([.228771987667295, 1.388585697525625, 18.416838684302089], dtype=DT)
LOGDET = 7.388692381087573


def sensitivity(t, order=0):
    a, b, c = .05884, 4.298, 21.80
    u, v = torch.exp(-a*t), torch.exp(-b*t)
    if order == 0:
        return torch.stack((-c*t*u, c*t*v, u-v), -1)
    if order == 1:
        return torch.stack((-c*(1-a*t)*u, c*(1-b*t)*v, -a*u+b*v), -1)
    return torch.stack((-c*(a*a*t-2*a)*u, c*(b*b*t-2*b)*v, a*a*u-b*b*v), -1)


def bounds(T):
    t = torch.linspace(0, T, 1_000_000, dtype=DT)
    return tuple(1.01 * float(torch.linalg.vector_norm(sensitivity(t, i), dim=1).max()) for i in range(3))


def rescore(t, w, points):
    S, P = sensitivity(t), sensitivity(points)
    M = S.T @ (w[:, None]*S)
    return float(torch.linalg.slogdet(M).logabsdet), (torch.linalg.solve(M, P.T).T * P).sum(1)


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    data = dict(environment=dict(cpu=platform.processor(), python=platform.python_version(),
                                 torch=torch.__version__, threads=torch.get_num_threads()), rows=[])
    for T in (24, 30):
        derivative_bounds = bounds(T)
        for n in (1001, 4001, 24001):
            tick = time.perf_counter()
            r = sampling_time_design(sensitivity, T, n_grid=n, derivative_bounds=derivative_bounds)
            seconds = time.perf_counter() - tick
            t, w = r["times"], r["weights"]
            logdet, d = rescore(t, w, torch.linspace(0, T, 100_000, dtype=DT))
            efficiency = math.exp((logdet-LOGDET)/3)
            groups = torch.bucketize(t, t.new_tensor([.6, 5.]))
            clusters = []
            for i in range(3):
                mask = (w > 1e-6) & (groups == i)
                mass = float(w[mask].sum())
                clusters.append(dict(weight=mass, mean_time=float(w[mask] @ t[mask])/mass if mass else None))
            match = all(c["mean_time"] is not None and abs(c["mean_time"] - x) <= T/(n-1)
                        for x, c in zip(NODES.tolist(), clusters))
            bug = max(efficiency, r["continuum_efficiency_bound"]+1-efficiency) > 1+1e-9
            verdict = "FAIL (bug)" if bug else "MATCH" if efficiency >= .999 and match else "NO MATCH"
            row = dict(T=T, n_grid=n, derivative_bounds=derivative_bounds, seconds=seconds, clusters=clusters,
                       logdet=logdet, efficiency=efficiency, max_d=float(d.max()), verdict=verdict,
                       **{k: r[k] for k in ("value", "grid_efficiency_bound", "continuum_efficiency_bound", "iterations")})
            data["rows"].append(row)
            (root/"results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            print(json.dumps(row), flush=True)
    lines = ["# §233 theophylline reference reproduction", "", str(data["environment"]),
             "", "Command: `python reports/p8-theophylline/bench.py`.",
             "Derivative bounds: float64 sup estimate, not certified.",
             "The paper was not accessed. This compares against the verified §233 reference from the recalled nominal values.", "",
             "|T|Grid|Seconds|Log det|Efficiency|Continuum bound|Max sensitivity|Verdict|",
             "|---:|---:|---:|---:|---:|---:|---:|---|"]
    lines += ["|{T}|{n_grid}|{seconds:.4f}|{logdet:.10f}|{efficiency:.10f}|{continuum_efficiency_bound:.10f}|{max_d:.8f}|{verdict}|".format(**r)
              for r in data["rows"]]
    if any(r["verdict"] != "MATCH" for r in data["rows"]):
        lines += ["", "Next change to try: inspect the measured cluster and sensitivity differences before changing the grid or claiming agreement."]
    (root/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
