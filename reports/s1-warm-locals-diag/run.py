"""Diagnose CUDA slowdown of warm-started _maximin_locals on S1-M2 (#2166)."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path.cwd()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.s1.cases import digest, load_case
from torchoed import maximin_design
import torchoed.solvers.maximin as maximin_mod


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _nvidia_driver() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return out
    except Exception:
        return "unknown"


def _run_one(
    F_dev: torch.Tensor,
    crit: str,
    device: str,
    *,
    locals_only: bool = False,
    n_scenarios: int | None = None,
) -> dict:
    if device == "cuda":
        # Untimed warm-up on CUDA only.
        if locals_only:
            _ = maximin_mod._maximin_locals(F_dev[:n_scenarios], crit, None, 1e-6, 1000)
        else:
            _ = maximin_design(F_dev, crit, method="interior", screen=True)
        _sync(device)

    per_scenario: list[dict] = []
    locals_s = 0.0
    orig_locals = maximin_mod._maximin_locals
    orig_approx = maximin_mod.approximate_design

    def wrapped_approx(*args, **kwargs):
        nonlocal per_scenario
        used_init = kwargs.get("initial_weights") is not None
        max_iter_arg = kwargs.get("max_iter")
        _sync(device)
        t0 = time.perf_counter()
        res = orig_approx(*args, **kwargs)
        _sync(device)
        dt = time.perf_counter() - t0
        if max_iter_arg != 0:
            w = res["weights"]
            per_scenario.append({
                "j": len(per_scenario),
                "wall_s": dt,
                "iterations": int(res["iterations"]),
                "reason": res.get("reason", "unknown"),
                "support_size": int((w > 1e-9).sum().item()),
                "used_initial_weights": used_init,
            })
        return res

    def wrapped_locals(*args, **kwargs):
        nonlocal locals_s
        _sync(device)
        t0 = time.perf_counter()
        out = orig_locals(*args, **kwargs)
        _sync(device)
        locals_s += time.perf_counter() - t0
        return out

    maximin_mod.approximate_design = wrapped_approx
    maximin_mod._maximin_locals = wrapped_locals
    try:
        _sync(device)
        t0 = time.perf_counter()
        if locals_only:
            target = F_dev if n_scenarios is None else F_dev[:n_scenarios]
            _ = wrapped_locals(target, crit, None, 1e-6, 1000)
            ratio_bound = None
            reason = "locals_only"
        else:
            res = maximin_design(F_dev, crit, method="interior", screen=True)
            ratio_bound = float(res["ratio_bound"])
            reason = str(res["reason"])
        _sync(device)
        wall_s = time.perf_counter() - t0
    finally:
        maximin_mod.approximate_design = orig_approx
        maximin_mod._maximin_locals = orig_locals

    iters = [r["iterations"] for r in per_scenario]
    iter_times = [
        r["wall_s"] / r["iterations"] for r in per_scenario if r["iterations"] > 0
    ]
    supps = [r["support_size"] for r in per_scenario]
    return {
        "crit": crit,
        "device": device,
        "locals_only": locals_only,
        "scenarios_run": len(per_scenario),
        "wall_s": wall_s,
        "locals_s": locals_s,
        "sum_iterations": int(sum(iters)),
        "median_iterations": float(statistics.median(iters)) if iters else 0.0,
        "median_iter_s": float(statistics.median(iter_times)) if iter_times else 0.0,
        "median_support_size": float(statistics.median(supps)) if supps else 0.0,
        "ratio_bound": ratio_bound,
        "reason": reason,
        "per_scenario": per_scenario,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), required=True)
    ap.add_argument("--crits", default="D,A")
    ap.add_argument("--cpu-a-scenarios", type=int, default=0,
                    help="If >0, run CPU A via _maximin_locals(F[:N]) directly.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA not available"
    else:
        torch.set_num_threads(1)

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    check_out = subprocess.check_output(
        [sys.executable, "benchmarks/s1/cases.py", "--check"], cwd=REPO
    ).decode().strip()
    F = load_case("S1-M2")
    in_sha = digest(F)
    F_dev = F.cuda() if args.device == "cuda" else F
    _sync(args.device)

    rows = []
    for crit in [c.strip() for c in args.crits.split(",") if c.strip()]:
        if args.device == "cpu" and crit == "A" and args.cpu_a_scenarios > 0:
            row = _run_one(
                F_dev, crit, args.device,
                locals_only=True, n_scenarios=args.cpu_a_scenarios,
            )
        else:
            row = _run_one(F_dev, crit, args.device)
        row["label"] = args.label
        rows.append(row)
        print(
            f"[{args.label}/{args.device}] {crit} scen={row['scenarios_run']} "
            f"wall={row['wall_s']:.3f}s locals={row['locals_s']:.3f}s "
            f"sum_it={row['sum_iterations']} med_it={row['median_iterations']:.1f} "
            f"med_it_s={row['median_iter_s']*1e3:.3f}ms rb={row['ratio_bound']} {row['reason']}",
            flush=True,
        )

    payload = {
        "label": args.label,
        "device": args.device,
        "sha": sha,
        "s1_check": check_out,
        "input_sha256": in_sha,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "nvidia_driver": _nvidia_driver(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
