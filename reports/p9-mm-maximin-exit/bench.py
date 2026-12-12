"""§231 fixed Michaelis–Menten reproduction for Issue #1622."""
import json
import math
import platform
from pathlib import Path
import time

import torch
from torchoed import box_hessian_bounds, maximin_design
from torchoed.robust import box_maximin_design

DT = torch.float64
CASES = (
    (1., 10., [.402699747849277, 1.], [.5, .5], [1., 10.], [.5, .5], .977990429626227),
    (.1, 1., [.137048884039105, .256883876759608, 1.], [.294847597227871, .214309047245979, .490843355526151],
     [.1, 1.], [.495764208706196, .504235791293804], .839248108154533),
    (.1, 10., [.097841766391153, .462728477573223, 1.], [.235221153036610, .320661131768562, .444117715194828],
     [.1, .424277234765, 10.], [.443279451042413, .052800605780683, .503919943176904], .794550302225656),
)


def grid(a, b, atoms, n):
    return torch.cat((torch.logspace(math.log10(a), math.log10(b), n, dtype=DT),
                      torch.tensor([a, b, *atoms], dtype=DT))).unique()


def features(x, k):
    q = k[..., None] + x
    return torch.stack((x / q, -x / q.square()), dim=-1)


def rescore(x, w, ks):
    x, w = x[w > 0], w[w > 0]
    i, j = torch.triu_indices(x.numel(), x.numel(), 1)
    a, b = x[i], x[j]
    local = ks / (2 * ks + 1)
    det_local = (.5 * local * (1 - local) / ((ks + local) * (ks + 1)).square()).square()
    parts = []
    for k in ks.split(max(1, min(1024, 1_000_000 // max(1, i.numel())))):
        z = k[:, None]
        cross = a * b * (b - a) / ((z + a) * (z + b)).square()
        parts.append((cross.square() @ (w[i] * w[j])))
    efficiency = (torch.cat(parts) / det_local).sqrt()
    idx = efficiency.argmin()
    return float(efficiency[idx]), float(ks[idx])


def box(x, a, b, **options):
    lo, hi = [torch.tensor([1., k], dtype=DT) for k in (a, b)]
    return box_maximin_design(
        lambda theta: features(x, theta[1]),
        lambda l, h: box_hessian_bounds("michaelis_menten", x, l, h), lo, hi,
        whiten=True,
        metric_hessian_bounds=lambda l, h, c: box_hessian_bounds("michaelis_menten", x, l, h, metric=c),
        **options,
    )


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    data = dict(environment=dict(cpu=platform.processor(), python=platform.python_version(),
                                 torch=torch.__version__, threads=torch.get_num_threads()), rows=[])
    for a, b, support, _, atoms, _, ref in CASES:
        for method in ("box", "finite"):
            n = 200 if method == "box" else 1000
            x = torch.cat((torch.arange(1, n + 1, dtype=DT) / n, torch.tensor(support, dtype=DT))).unique()
            tick = time.perf_counter()
            r = box(x, a, b, eps=.01, tol=1e-4, max_boxes=16) if method == "box" else maximin_design(
                features(x, grid(a, b, atoms, 200)), tol=1e-6, max_iter=2000)
            seconds = time.perf_counter() - tick
            value, k = rescore(x, r["weights"], grid(a, b, atoms, 100_000))
            verdict = "FAIL (bug)" if value > ref + 1e-9 else "MATCH" if value >= ref - 1e-3 else "NO MATCH"
            keys = ("lower", "upper", "boxes", "rounds", "reason", "ratio_bound", "iterations", "worst_efficiency_lower", "L", "U", "gap")
            stats = {key: (v if not isinstance(v, float) or math.isfinite(v) else str(v))
                     for key, v in r.items() if key in keys}
            row = dict(interval=[a, b], method=method, seconds=seconds, rescore=value, minimizing_K=k,
                       interior=a < k < b, reference=ref, verdict=verdict, solver=stats)
            if method == "box":
                row["grid_standardized_lower_efficiency"] = math.exp(r["lower"])
                row["lower_consistent_with_rescore"] = math.exp(r["lower"]) <= value + 1e-9
            data["rows"].append(row)
            (root / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(row), flush=True)
    lines = ["# §231 Michaelis–Menten reproduction", "", str(data["environment"]),
             "", "Command: `python reports/p9-mm-maximin-exit/bench.py`.",
             "", "box B&B budget-limited (tol 1e-4, max_boxes 16): not a certificate.",
             "finite-scenario solve budget-limited (max_iter 2000): not converged unless reason = certified.",`n             "The exponential of the box lower bound uses grid-standardized units.", "",
             "|K interval|Solver|Seconds|Continuum rescore|Minimizing K|Verdict|",
             "|---|---|---:|---:|---:|---|"]
    for row in data["rows"]:
        lines.append("|{interval}|{method}|{seconds:.3f}|{rescore:.12f}|{minimizing_K:.9g}|{verdict}|".format(**row))
    lines += ["", "See results.json for box bounds, termination, and interior-minimum flags.",
              "", "Next change to try: assess the separately dispatched one-dimensional curvature certificates."]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
