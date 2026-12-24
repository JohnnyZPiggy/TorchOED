"""Benchmark S1-M2 CUDA A with CPU local solves vs base (#2241)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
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
import torchoed.solvers.maximin as mm_mod


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@contextmanager
def _locals_timer(device: str):
    stats = {"calls": 0, "inclusive_s": 0.0}
    orig = mm_mod._maximin_locals

    def wrapped(*args, **kwargs):
        _sync(device)
        t0 = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            _sync(device)
            stats["calls"] += 1
            stats["inclusive_s"] += time.perf_counter() - t0

    mm_mod._maximin_locals = wrapped
    try:
        yield stats
    finally:
        mm_mod._maximin_locals = orig


def _run_one(F: torch.Tensor, crit: str, device: str, warmup: bool = True) -> dict:
    if warmup:
        maximin_design(F, crit, method="interior", screen=True)
        _sync(device)
    if device == "cuda":
        torch.cuda.empty_cache()
    with _locals_timer(device) as lstats:
        _sync(device)
        t0 = time.perf_counter()
        res = maximin_design(F, crit, method="interior", screen=True)
        _sync(device)
        wall_s = time.perf_counter() - t0
    return {
        "criterion": crit,
        "device": device,
        "wall_s": round(wall_s, 6),
        "locals_calls": int(lstats["calls"]),
        "locals_inclusive_s": round(lstats["inclusive_s"], 6),
        "iterations": int(res["iterations"]),
        "ratio_bound": float(res["ratio_bound"]),
        "ratio_bound_certified": (
            float(res["ratio_bound_certified"])
            if "ratio_bound_certified" in res and res["ratio_bound_certified"] is not None
            else None
        ),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
        "reason": str(res["reason"]),
    }


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _gpu_info() -> dict:
    info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["total_memory_gb"] = round(props.total_memory / (1024**3), 2)
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        info["nvidia_smi"] = None
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "head", "merge"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-json", type=Path)
    ap.add_argument("--head-json", type=Path)
    ap.add_argument("--test-status", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "merge":
        base = json.loads(args.base_json.read_text(encoding="utf-8"))
        head = json.loads(args.head_json.read_text(encoding="utf-8"))
        ca_base = base["runs"]["cuda_a_base"]["wall_s"]
        ca_head = head["runs"]["cuda_a_head"]["wall_s"]
        cpu_head = head["runs"]["cpu_a_head"]["wall_s"]
        g1 = ca_head <= 0.85 * ca_base
        g2 = ca_head <= cpu_head
        merged = {
            "issue": 2241,
            "base_sha": base["git_sha"],
            "head_sha": head["git_sha"],
            "s1_check": head["s1_check"],
            "env": head["env"],
            "cuda_test_2238": args.test_status,
            "runs": {
                **base["runs"],
                **head["runs"],
            },
            "predictions": {
                "G1": {
                    "description": "CUDA A head wall <= 0.85 x CUDA A base wall",
                    "cuda_a_head_wall_s": ca_head,
                    "cuda_a_base_wall_s": ca_base,
                    "ratio": round(ca_head / ca_base, 6),
                    "verdict": "HIT" if g1 else "MISS",
                },
                "G2": {
                    "description": "CUDA A head wall <= CPU A head wall on the same VM",
                    "cuda_a_head_wall_s": ca_head,
                    "cpu_a_head_wall_s": cpu_head,
                    "ratio": round(ca_head / cpu_head, 6),
                    "verdict": "HIT" if g2 else "MISS",
                },
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(merged["predictions"], indent=2))
        return

    check = subprocess.run(
        [sys.executable, "benchmarks/s1/cases.py", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    F_cpu = load_case("S1-M2")
    F_cuda = F_cpu.cuda()
    runs: dict[str, dict] = {}
    if args.mode == "base":
        runs["cuda_a_base"] = _run_one(F_cuda, "A", "cuda", warmup=True)
    else:
        runs["cuda_a_head"] = _run_one(F_cuda, "A", "cuda", warmup=True)
        runs["cuda_d_head"] = _run_one(F_cuda, "D", "cuda", warmup=True)
        torch.set_num_threads(1)
        runs["cpu_a_head"] = _run_one(F_cpu, "A", "cpu", warmup=True)

    payload = {
        "git_sha": _git_sha(),
        "s1_check": check.stdout.strip(),
        "env": _gpu_info(),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
