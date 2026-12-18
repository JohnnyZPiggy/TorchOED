"""Issue #2149: S1-M1/M2 D/A lazy certificate scan (§306) on CUDA vs screen=False."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from benchmarks.s1.cases import load_case
from torchoed import maximin_design


def _run_cmd(cmd: list[str]) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "wall_s": round(time.perf_counter() - t0, 3),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _env_info() -> dict:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
            )
            info["nvidia_smi"] = smi.stdout.strip()
        except Exception as exc:
            info["nvidia_smi_error"] = str(exc)
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        info["git_sha"] = sha.stdout.strip()
    except Exception as exc:
        info["git_sha_error"] = str(exc)
    return info


def _bench_cuda(F_cuda: torch.Tensor, crit: str, screen: bool) -> dict:
    # One warm-up call (not timed)
    _ = maximin_design(F_cuda, crit, method="interior", screen=screen)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = maximin_design(F_cuda, crit, method="interior", screen=screen)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    evals = res.get("_lazy_evals")
    return {
        "wall_s": round(wall, 4),
        "rounds": len(evals) if evals is not None else None,
        "lazy_evals": evals,
        "iterations": int(res["iterations"]),
        "screened": int(res["screened"]) if "screened" in res else None,
        "ratio_bound": float(res["ratio_bound"]),
        "reason": str(res["reason"]),
    }


def _bench_cpu(F_cpu: torch.Tensor, crit: str, screen: bool) -> dict:
    t0 = time.perf_counter()
    res = maximin_design(F_cpu, crit, method="interior", screen=screen)
    wall = time.perf_counter() - t0
    evals = res.get("_lazy_evals")
    return {
        "wall_s": round(wall, 4),
        "rounds": len(evals) if evals is not None else None,
        "lazy_evals": evals,
        "iterations": int(res["iterations"]),
        "screened": int(res["screened"]) if "screened" in res else None,
        "ratio_bound": float(res["ratio_bound"]),
        "reason": str(res["reason"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="S1-M1/M2 CUDA lazy scan benchmark (#2149).")
    parser.add_argument("--out", type=Path, default=Path("reports/s1-lazy-cuda/results.json"))
    parser.add_argument("--skip-cpu-m2", action="store_true", help="Skip CPU reference on S1-M2.")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for #2149"

    out: dict = {
        "issue": 2149,
        "env": _env_info(),
        "s1_check": _run_cmd([sys.executable, "benchmarks/s1/cases.py", "--check"]),
        "step1_pytest": _run_cmd(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_maximin_lazy_306.py",
                "tests/test_maximin_screen_299.py",
                "tests/test_maximin_screen_a_302.py",
            ]
        ),
        "step2": [],
    }
    print("ENV:", json.dumps(out["env"], indent=2), flush=True)
    print("S1 CHECK rc=", out["s1_check"]["returncode"], flush=True)
    print(out["s1_check"]["stdout"], flush=True)
    print("STEP 1 PYTEST rc=", out["step1_pytest"]["returncode"], flush=True)
    print(out["step1_pytest"]["stdout"], flush=True)

    for case_id in ("S1-M1", "S1-M2"):
        F_cpu = load_case(case_id)
        F_cuda = F_cpu.cuda()
        for crit in ("D", "A"):
            for screen in (False, True):
                print(f"Running {case_id} {crit} screen={screen} (CUDA)...", flush=True)
                cuda_res = _bench_cuda(F_cuda, crit, screen)
                cpu_res = None
                delta_rb = None
                if not (args.skip_cpu_m2 and case_id == "S1-M2"):
                    print(f"Running {case_id} {crit} screen={screen} (CPU)...", flush=True)
                    cpu_res = _bench_cpu(F_cpu, crit, screen)
                    delta_rb = abs(cuda_res["ratio_bound"] - cpu_res["ratio_bound"])
                row = {
                    "case": case_id,
                    "criterion": crit,
                    "screen": screen,
                    "cuda": cuda_res,
                    "cpu": cpu_res,
                    "delta_ratio_bound": delta_rb,
                }
                out["step2"].append(row)
                print(
                    f"  DONE {case_id} {crit} screen={screen}: "
                    f"cuda_wall={cuda_res['wall_s']}s rb={cuda_res['ratio_bound']:.12f} "
                    f"reason={cuda_res['reason']} evals={cuda_res['lazy_evals']} "
                    f"delta_rb={delta_rb}",
                    flush=True,
                )
        del F_cuda, F_cpu
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
