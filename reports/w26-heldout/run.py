"""Week 26 frozen held-out H71-H72, run once as-is (#2182)."""
from __future__ import annotations

import json, platform, subprocess, time
from pathlib import Path
import torch
from torchoed import maximin_design
from torchoed.causal import graph_posterior_rate_allocation

ROOT, DT = Path(__file__).resolve().parent, torch.float64


def main() -> None:
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    c_all = time.process_time()

    # H71: P16 §300 objective, skewed posterior
    t0, c0 = time.perf_counter(), time.process_time()
    graphs = torch.zeros((2, 2, 2), dtype=torch.bool)
    graphs[0, 1, 0] = True  # 0 -> 1
    graphs[1, 0, 1] = True  # 1 -> 0
    prior = torch.tensor([0.8, 0.2], dtype=DT)
    weight_means = graphs.to(DT)
    weight_covs = [torch.zeros((1, 1), dtype=DT), torch.zeros((1, 1), dtype=DT)]
    sigma = torch.tensor([1.0, 1.0], dtype=DT)
    targets = [(), (0,), (1,)]
    r71 = graph_posterior_rate_allocation(
        graphs, prior, weight_means, weight_covs, sigma, targets, weight_draws=2,
    )
    w71 = r71["weights"]
    val71 = float(r71["value"])
    do0_w = float(w71[1].item())
    s71, cpu71 = time.perf_counter() - t0, time.process_time() - c0
    ok71 = (0.399 <= val71 <= 0.4 + 1e-12) and (do0_w >= 0.95)
    row71 = {
        "case": "H71",
        "api": "graph_posterior_rate_allocation(..., weight_draws=2)",
        "value": val71,
        "value_ref": 0.4,
        "se": float(r71["se"]),
        "weights": [float(x) for x in w71],
        "do0_weight": do0_w,
        "do0_weight_ref": 1.0,
        "iterations": int(r71["iterations"]),
        "weight_sum": float(w71.sum().item()),
        "min_weight": float(w71.min().item()),
        "threshold": "value in [0.399, 0.4+1e-12] and do(0) weight >= 0.95",
        "verdict": "MATCH" if ok71 else "MISMATCH",
        "wall_seconds": round(s71, 4),
        "cpu_seconds": round(cpu71, 4),
    }

    # H72: P3 §299 screening on exponential decay
    t0, c0 = time.perf_counter(), time.process_time()
    x = torch.linspace(0.0, 1.0, 20001, dtype=DT)
    b = torch.linspace(1.0, 5.0, 4, dtype=DT)
    ex = torch.exp(-b[:, None] * x[None, :])
    F = torch.stack([ex, -x[None, :] * ex], dim=-1)
    r72 = maximin_design(F, "D", method="interior", screen=True)
    w72 = r72["weights"]
    wel = float(r72["worst_efficiency_lower"])
    rb = float(r72["ratio_bound"])
    reason = str(r72["reason"])
    screened = int(r72["screened"])
    supp = [int(i) for i in torch.nonzero(w72 > 1e-6, as_tuple=False).flatten().tolist()]
    s72, cpu72 = time.perf_counter() - t0, time.process_time() - c0
    ok72 = (reason == "certified") and (0.7875502 <= wel <= 0.7875513) and (screened >= 1)
    row72 = {
        "case": "H72",
        "api": 'maximin_design(F, "D", method="interior", screen=True)',
        "reason": reason,
        "worst_efficiency_lower": wel,
        "worst_efficiency_lower_ref": 0.787551218136087,
        "ratio_bound": rb,
        "ratio_bound_ref": 0.9999999932099,
        "screened": screened,
        "support_gt_1e-6": supp,
        "iterations": int(r72["iterations"]),
        "weight_sum": float(w72.sum().item()),
        "min_weight": float(w72.min().item()),
        "threshold": 'reason == "certified", worst_efficiency_lower in [0.7875502, 0.7875513], screened >= 1',
        "verdict": "MATCH" if ok72 else "MISMATCH",
        "wall_seconds": round(s72, 4),
        "cpu_seconds": round(cpu72, 4),
    }

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {
        "git_sha": sha,
        "library_sha": sha,
        "cpu": platform.processor(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": 1,
        "wall_seconds": round(time.perf_counter() - t_all, 4),
        "cpu_seconds": round(time.process_time() - c_all, 4),
    }
    out = {"meta": meta, "rows": [row71, row72]}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
