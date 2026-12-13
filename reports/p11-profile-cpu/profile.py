"""Bounded CPU profiles of the W74 search paths."""

import argparse
from collections import defaultdict
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

# Avoid shadowing the standard-library profile module in compiler imports.
script_dir = str(Path(__file__).resolve().parent)
if script_dir in sys.path:
    sys.path.remove(script_dir)

import torch
import torchoed

OPS = {
    "gram": {"aten::mm", "aten::bmm", "aten::matmul"},
    "factorization/solve": {"aten::linalg_cholesky", "aten::linalg_cholesky_ex",
                            "aten::linalg_solve_triangular", "aten::cholesky_solve",
                            "aten::_cholesky_solve_helper", "aten::linalg_eigh", "aten::_linalg_eigh"},
    "sensitivity reductions": {"aten::square", "aten::pow", "aten::sum", "aten::amax", "aten::mul"},
    "projection": {"aten::sort", "aten::cumsum", "aten::clamp", "aten::clamp_min"},
    "top-k": {"aten::topk", "aten::sort"},
}
APPROX = [
    f"approximate:{criterion}:{method}:{m}"
    for m in (10_000, 100_000) for criterion in ("D", "A")
    for method in ("multiplicative", "away", "mirror", "pdhg")
]
CASES = APPROX + ["exchange", "maximin", "sensor", "subset"]
HELPERS = {
    "multiplicative": ("solvers.approximate", "_multiplicative_design"),
    "mirror": ("solvers.multiplicative", "_burg_step"),
    "away": ("solvers.frank_wolfe", "_exact_step"),
    "pdhg": ("solvers.pdhg", "_pdhg_bounds"),
    "exchange": ("solvers.exchange", "_rank_four_ratios"),
    "maximin": ("solvers.maximin", "_maximin_locals"),
    "sensor": ("solvers.sensor", "_woodbury_step"),
    "subset": ("selection", "_select_subset_v"),
}


def fixture(case):
    rng = torch.Generator().manual_seed(1703)

    def features(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=rng)

    if case.startswith("approximate:"):
        _, criterion, method, size = case.split(":")
        F = features(int(size), 10)
        return F.shape, lambda: torchoed.approximate_design(
            F, criterion, method=method, tol=1e-6, max_iter=20_000)
    if case == "exchange":
        axis = torch.linspace(-1, 1, 9, dtype=torch.float64)
        x = torch.cartesian_prod(axis, axis, axis, axis)
        interactions = [x[:, i] * x[:, j] for i in range(4) for j in range(i + 1, 4)]
        F = torch.column_stack((torch.ones_like(x[:, 0]), x, x.square(), *interactions))
        return F.shape, lambda: torchoed.optimal_design(F, 30, generator=torch.Generator().manual_seed(1703))
    if case == "maximin":
        F = features(8, 2000, 6)
        return F.shape, lambda: torchoed.maximin_design(F)
    if case == "sensor":
        G = features(2000, 500)
        K = G @ G.T / 500
        return G.shape, lambda: torchoed.sensor_placement(K, k=20)
    F = features(100_000, 32)
    return F.shape, lambda: torchoed.select_subset(F, k=100)


def peak_rss_bytes():
    if os.name != "nt":
        import resource
        factor = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_memory.restype = wintypes.BOOL
    if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.peak_working_set


def timed(call):
    start = time.perf_counter()
    result = call()
    return time.perf_counter() - start, result


def quality(result):
    bound = result.get("efficiency_bound")
    return {"iterations": result.get("iterations"), "efficiency_bound": float(bound) if bound is not None else None}


def classify(op, shapes, candidate_count):
    if op in OPS["gram"] and len(shapes) >= 2:
        a, b = shapes[:2]
        if len(a) >= 2 and len(b) >= 2 and a[-1] == b[-2] == candidate_count and a[-2] == b[-1]:
            return "gram"
    if op in OPS["factorization/solve"]:
        return "factorization/solve"
    over_candidates = any(candidate_count in shape for shape in shapes)
    if op in OPS["sensitivity reductions"] and over_candidates:
        return "sensitivity reductions"
    if op == "aten::topk" or (op == "aten::sort" and over_candidates):
        return "top-k"
    if op in OPS["projection"]:
        return "projection"
    return "other"


def eager_profile(case):
    shape, call = fixture(case)
    start_rss = peak_rss_bytes()
    call()
    timed_runs = [timed(call) for _ in range(3)]
    peak_increase = peak_rss_bytes() - start_rss
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as trace:
        call()
    ops = []
    totals = defaultdict(float)
    for event in trace.key_averages(group_by_input_shape=True):
        family = classify(event.key, event.input_shapes, shape[-2])
        totals[family] += event.self_cpu_time_total
        ops.append({"op": event.key, "shapes": event.input_shapes, "self_cpu_us": event.self_cpu_time_total})
    times = [item[0] for item in timed_runs]
    return {
        "case": case, "shape": list(shape), "status": "MEASURED", "seconds": times,
        "median_seconds": statistics.median(times), "min_seconds": min(times),
        "peak_rss_increase_bytes": peak_increase, **quality(timed_runs[-1][1]),
        "family_share": {key: totals[key] / sum(totals.values()) for key in (*OPS, "other")},
        "top_ops": sorted(ops, key=lambda op: op["self_cpu_us"], reverse=True)[:10],
    }


def compiled_profile(case):
    _, call = fixture(case)
    method = case.split(":")[2] if case.startswith("approximate:") else case
    module_name, helper = HELPERS[method]
    module = importlib.import_module(f"torchoed.{module_name}")
    eager = quality(call())
    original = getattr(module, helper)
    setup_seconds, compiled = timed(lambda: torch.compile(original, mode="default"))
    # Accumulate compiler backend wall time separately via Dynamo's compile metric.
    from torch._dynamo.utils import compilation_time_metrics
    metric = "compile_fx_inner"
    before = sum(compilation_time_metrics.get(metric, []))
    with patch.object(module, helper, compiled):
        first_seconds, first = timed(call)
        runs = [timed(call) for _ in range(3)]
    after = sum(compilation_time_metrics.get(metric, []))
    bounds = (eager["efficiency_bound"], quality(first)["efficiency_bound"])
    comparable = (
        eager["iterations"] is not None and all(bound is not None for bound in bounds)
        and math.isclose(*bounds, rel_tol=1e-12)
        and all(quality(result)["iterations"] == eager["iterations"] and
                quality(result)["efficiency_bound"] is not None and
                math.isclose(quality(result)["efficiency_bound"], bounds[0], rel_tol=1e-12)
                for _, result in [(first_seconds, first), *runs])
    )
    return {"case": case, "helper": f"{module_name}.{helper}",
            "status": "MEASURED" if comparable else "NOT_COMPARABLE",
            "compile_setup_seconds": setup_seconds, "compile_backend_seconds": after - before,
            "first_call_seconds": first_seconds,
            "compiled_median_seconds": statistics.median(seconds for seconds, _ in runs),
            "eager_quality": eager, "compiled_quality": quality(runs[-1][1])}


def run_child(args, mode, case, deadline):
    limit = min(180, deadline - time.monotonic())
    if limit <= 0:
        return {"case": case, "status": "NOT_RUN", "reason": "30 minute total budget"}
    command = [sys.executable, __file__, "--cores", str(args.cores), "--worker", mode, case]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        try:
            stdout, stderr = child.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                               capture_output=True, timeout=10)
            else:
                child.kill()
            return {"case": case, "status": "NOT_RUN", "reason": f"{limit:.1f} s worker budget"}
        if child.returncode:
            tail = stderr.strip().splitlines()[-4:]
            return {"case": case, "status": "BLOCKED", "reason": " / ".join(tail), "exit": child.returncode}
    return json.loads(stdout.strip().splitlines()[-1])


def run(args):
    started = time.monotonic()
    deadline = started + 1790
    root = Path(__file__).resolve().parents[2]
    data = {"environment": {"os": platform.platform(), "cpu": args.cpu, "physical_cores": args.cores,
                            "torch_threads": args.cores, "python": platform.python_version(),
                            "torch": torch.__version__, "main_sha": args.main_sha,
                            "rss": "resource peak RSS" if os.name != "nt" else "Windows peak working set"},
            "paths": [], "compile": []}
    output = root / "reports/p11-profile-cpu/results.json"
    for case in CASES:
        record = run_child(args, "eager", case, deadline)
        data["paths"].append(record)
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(case, record["status"], flush=True)
    ranked = sorted((record for record in data["paths"] if record["status"] == "MEASURED"),
                    key=lambda r: r["family_share"]["gram"] + r["family_share"]["sensitivity reductions"], reverse=True)
    for record in ranked[:2]:
        data["compile"].append(run_child(args, "compile", record["case"], deadline))
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    data["elapsed_seconds"] = time.monotonic() - started
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--cpu")
    parser.add_argument("--main-sha")
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(args.cores)
    torch.set_num_interop_threads(1)
    if args.worker:
        mode, case = args.worker
        print(json.dumps((eager_profile if mode == "eager" else compiled_profile)(case)))
    else:
        run(args)
