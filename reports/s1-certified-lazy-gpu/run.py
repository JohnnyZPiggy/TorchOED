"""Same-host CUDA vs CPU S1-M2 benchmark for certified §311 lazy maximin skip (#2185)."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from benchmarks.s1.cases import load_case
from torchoed import maximin_design


def _run_cell(F: torch.Tensor, crit: str, screen: bool, device: str) -> dict:
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = maximin_design(F, crit, method="interior", screen=screen)
    if device == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    le = res.get("_lazy_evals")
    mean_lazy = (sum(le) / len(le)) if le else (float(res["lazy_evaluated"]) if "lazy_evaluated" in res else None)
    return {
        "device": device,
        "criterion": crit,
        "screen": screen,
        "wall_s": wall,
        "iterations": int(res["iterations"]),
        "ratio_bound": float(res["ratio_bound"]),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "reason": str(res["reason"]),
        "screened": int(res["screened"]) if "screened" in res else None,
        "lazy_evaluated": int(res["lazy_evaluated"]) if "lazy_evaluated" in res else None,
        "mean_lazy_evaluated": mean_lazy,
        "lazy_evals": list(le) if le else None,
    }


def main() -> None:
    torch.set_num_threads(1)
    out_dir = Path(__file__).resolve().parent
    chk = subprocess.run(
        [sys.executable, str(REPO / "benchmarks/s1/cases.py"), "--check"],
        capture_output=True, text=True, check=True,
    )
    print(chk.stdout, end="", flush=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    assert torch.cuda.is_available(), "CUDA not available"
    gpu_name = torch.cuda.get_device_name(0)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]

    F_cpu = load_case("S1-M2")
    F_cuda = F_cpu.cuda()

    # One untimed CUDA warm-up
    print("Warm-up CUDA D screen=True...", flush=True)
    _ = maximin_design(F_cuda, "D", method="interior", screen=True)
    torch.cuda.synchronize()

    rows = []
    for device, F in (("cuda", F_cuda), ("cpu", F_cpu)):
        for crit in ("D", "A"):
            for screen in (True, False):
                print(f"Running device={device} crit={crit} screen={screen}...", flush=True)
                r = _run_cell(F, crit, screen, device)
                rows.append(r)
                print(
                    f"  wall={r['wall_s']:.3f}s rb={r['ratio_bound']:.9f} "
                    f"reason={r['reason']} mean_lazy={r['mean_lazy_evaluated']}",
                    flush=True,
                )

    ratios = {}
    for device in ("cuda", "cpu"):
        for crit in ("D", "A"):
            t_on = next(r["wall_s"] for r in rows if r["device"] == device and r["criterion"] == crit and r["screen"])
            t_off = next(r["wall_s"] for r in rows if r["device"] == device and r["criterion"] == crit and not r["screen"])
            ratios[f"{device}_{crit}"] = t_on / t_off

    out = {
        "library_sha": sha,
        "host": {
            "gpu": gpu_name,
            "driver": driver,
            "cpu": platform.processor(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cpu_threads": torch.get_num_threads(),
        },
        "s1_check": chk.stdout.strip().splitlines(),
        "rows": rows,
        "ratios_screen_on_over_off": ratios,
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
