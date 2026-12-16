"""Week 24 frozen held-out H66-H68, run once as-is (#1298)."""
from __future__ import annotations

import json, math, platform, subprocess, time
from pathlib import Path
import torch
from torchoed import e_optimal_design, kiefer_design, maximin_design

ROOT, DT = Path(__file__).resolve().parent, torch.float64


def _rec(cid: str, api: str, res: dict, metric: float, thresh: float, sec: float) -> dict:
    w = res["weights"]
    cert = float(res["efficiency_bound"] if "efficiency_bound" in res else res["ratio_bound"])
    reason = str(res["reason"]) if "reason" in res else ("tol" if cert >= 1.0 - 1e-4 else "max_iter")
    return {
        "case": cid, "api": api, "metric": metric, "verdict": "MATCH" if metric >= thresh else "NO_MATCH",
        "certificate": cert, "iterations": int(res["iterations"]),
        "reason": reason, "weight_sum": float(w.sum()), "min_weight": float(w.min()), "seconds": round(sec, 4),
    }


def main() -> None:
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    x66 = torch.arange(1001, dtype=DT) / 1000
    F66 = torch.stack((torch.ones_like(x66), x66), dim=1)
    t0 = time.perf_counter()
    r66 = e_optimal_design(F66, method="adaptive")
    s66 = time.perf_counter() - t0
    M66 = (F66.T * r66["weights"]) @ F66
    m66 = float(torch.linalg.eigvalsh(M66)[0]) / 0.2

    x67 = -1.0 + 2.0 * torch.arange(1001, dtype=DT) / 1000
    F67 = torch.stack((torch.ones_like(x67), x67, x67.square()), dim=1)
    t0 = time.perf_counter()
    r67 = kiefer_design(F67, -0.5)
    s67 = time.perf_counter() - t0
    M67 = (F67.T * r67["weights"]) @ F67
    ev67 = torch.linalg.eigvalsh(M67)
    m67 = float((ev67.pow(-0.5).mean()).pow(-2.0)) / 0.43379875787377688

    x68 = torch.tensor([0.1, 0.5, 1.0], dtype=DT)
    F68 = torch.stack([torch.stack((x68 / (b + x68), -x68 / (b + x68).square()), dim=1) for b in (0.5, 1.0)])
    t0 = time.perf_counter()
    r68 = maximin_design(F68, "D")
    s68 = time.perf_counter() - t0
    c68 = (-5.716204994654754, -8.553332238032095)
    R68 = min(math.exp((float(torch.linalg.slogdet((F68[j].T * r68["weights"]) @ F68[j]).logabsdet) - c68[j]) / 2.0) for j in (0, 1))
    m68 = R68 / 0.9781440654448

    rows = [
        _rec("H66", 'e_optimal_design(F, method="adaptive")', r66, m66, 1.0 - 1e-3, s66),
        _rec("H67", "kiefer_design(F, -0.5)", r67, m67, 1.0 - 1e-6, s67),
        _rec("H68", 'maximin_design(F, "D")', r68, m68, 1.0 - 1e-6, s68),
    ]
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {"library_sha": sha, "cpu": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "threads": 1, "wall_seconds": round(time.perf_counter() - t_all, 4)}
    (ROOT / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"meta": meta, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
