"""Bounded CUDA/CPU W74 counterpart; executed by the pinned Colab controller."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import time

import torch

CONTENT = Path("/content")
ROOT = CONTENT / "p11-profile-source"
OUT = CONTENT / "g1-crossover.json"
SOURCE = "9a33efff05b6518919bef05f3baad8152969ffbf"
OPS = {
    "Gram": ("aten::mm", "aten::bmm", "aten::matmul", "gemm", "gemv"),
    "factorization/solve": ("cholesky", "trsm", "linalg_solve", "eigh", "potrf"),
    "sensitivity/reduction": ("aten::square", "aten::sum", "aten::amax", "reduce"),
    "top-k": ("aten::sort", "aten::topk", "radixsort"),
    "projection": ("aten::cumsum", "aten::clamp", "scan"),
}
CASES = [f"approximate:{criterion}:{method}:{size}" for size in (100_000, 1_000_000)
         for criterion in ("D", "A") for method in ("multiplicative", "away", "mirror", "pdhg")]
CASES += ["exchange", "maximin", "sensor", "subset"]


def save(data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    for path, payload in ((OUT, raw), (OUT.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode())):
        temp = path.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(path)


def cap(seconds):
    signal.setitimer(signal.ITIMER_REAL, max(.01, seconds))


def time_call(call, device):
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    answer = call()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start, answer


def numeric(answer):
    return {key: float(answer[key]) for key in ("value", "objective", "efficiency_bound", "iterations")
            if key in answer}


def module_fixture():
    spec = importlib.util.spec_from_file_location("cpu_profile", ROOT / "reports/p11-profile-cpu/profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(case, device, maximum):
    import torchoed as oed
    rng = torch.Generator().manual_seed(1703)

    def features(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=rng).to(device)

    if case.startswith("approximate:"):
        _, criterion, method, size = case.split(":")
        F = features(int(size), 10)
        return F.shape, lambda: oed.approximate_design(F, criterion, method=method, tol=1e-6, max_iter=maximum)
    if case == "exchange":
        x = torch.cartesian_prod(*[torch.linspace(-1, 1, 9, dtype=torch.float64)] * 4).to(device)
        columns = [x[:, i] * x[:, j] for i in range(4) for j in range(i + 1, 4)]
        F = torch.column_stack((torch.ones_like(x[:, 0]), x, x.square(), *columns))
        return F.shape, lambda: oed.optimal_design(F, 30, generator=torch.Generator().manual_seed(1703))
    if case == "maximin":
        F = features(8, 2000, 6)
        return F.shape, lambda: oed.maximin_design(F)
    if case == "sensor":
        G = features(2000, 500)
        K = G @ G.mT / 500
        return G.shape, lambda: oed.sensor_placement(K, k=20)
    F = features(100_000, 32)
    return F.shape, lambda: oed.select_subset(F, k=100)


def smoke(callback, deadline):
    cap(min(180, deadline - time.monotonic()))
    started = time.perf_counter()
    try:
        return {"status": "PASS", "wall_seconds": time.perf_counter() - started, **callback()}
    except Exception as error:
        return {"status": "FAIL", "seconds": time.perf_counter() - started,
                "error": f"{type(error).__name__}: {error}"}
    finally:
        cap(0)


def keops():
    install = subprocess.run([sys.executable, "-m", "pip", "install", "pykeops"], timeout=100,
                             text=True, capture_output=True)
    if install.returncode:
        raise RuntimeError(install.stderr.strip()[-1200:])
    from pykeops.torch import LazyTensor
    x = torch.randn((100_000, 10), dtype=torch.float64, generator=torch.Generator().manual_seed(1704)).cuda()
    a = torch.linspace(1, 2, 10, dtype=x.dtype, device=x.device)
    seconds, got = time_call(lambda: (
        LazyTensor(x[:, None, :]) * LazyTensor((a * x)[:, None, :])).sum(-1).sum(1).flatten(), "cuda")
    return {"seconds": seconds, "max_abs": float((got - (x.square() * a).sum(-1)).abs().max())}


def compile_smoke(device):
    x = torch.arange(12, dtype=torch.float64, device=device).reshape(4, 3)
    fn = torch.compile(lambda a: a.square().sum(-1), mode="default")
    seconds, answer = time_call(lambda: fn(x), device)
    return {"seconds": seconds, "max_abs": float((answer - x.square().sum(-1)).abs().max())}


def float32_search(case):
    from torchoed import approximate_design
    _, criterion, method, size = case.split(":")
    if method != "multiplicative":
        return {"status": "NOT_RUN", "reason": "The frozen FP32 search is multiplicative; no validated float32 variant for this method"}
    F = torch.randn(int(size), 10, generator=torch.Generator().manual_seed(1703), dtype=torch.float64).cuda()
    X = F.float()
    w = X.new_full((X.shape[0],), 1 / X.shape[0])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(2000):
        H = torch.cholesky_inverse(torch.linalg.cholesky(X.mT @ (w[:, None] * X)))
        Y = X @ H
        if criterion == "D":
            w = w * (X * Y).sum(1) / 10
        else:
            w = w * (Y.square().sum(1) / H.trace()).sqrt()
            w = w / w.sum()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    w64 = w.double()
    w64 /= w64.sum()
    verify, result = time_call(lambda: approximate_design(F, criterion, method="multiplicative",
                                                        initial_weights=w64, max_iter=0), "cuda")
    return {"status": "PASS", "seconds": seconds, "verify_seconds": verify,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(), **numeric(result), "search_iterations": 2000}


def profile(case, data, deadline):
    row = {"case": case}
    data["rows"].append(row)
    for device in ("cuda", "cpu"):
        cap(min(125, deadline - time.monotonic()))
        row[device] = {"status": "RUNNING"}
        save(data)
        try:
            shape, call = fixture(case, device, 2000)
            row["shape"] = list(shape)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            seconds, answer = time_call(call, device)
            row[device] = {"status": "PASS", "seconds": seconds, **numeric(answer)}
            if device == "cuda":
                row[device]["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        except Exception as error:
            row[device] = {"status": "NOT_RUN" if isinstance(error, TimeoutError) else "FAIL",
                           "error": f"{type(error).__name__}: {error}"}
        finally:
            cap(0)
            save(data)
    if all(row[d]["status"] == "PASS" for d in ("cpu", "cuda")):
        row["cpu_over_cuda"] = row["cpu"]["seconds"] / row["cuda"]["seconds"]

    if row["cuda"]["status"] == "PASS" and time.monotonic() < deadline:
        cap(min(100, deadline - time.monotonic()))
        try:
            _, call = fixture(case, "cuda", 200)
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities, record_shapes=True) as trace:
                _, answer = time_call(call, "cuda")
            events = trace.events()
            totals = {name: 0. for name in OPS}
            totals["other"] = 0.
            kernels = {}
            syncs = sum(event.name in ("aten::item", "aten::_local_scalar_dense") for event in events)
            for event in events:
                if str(event.device_type).endswith("CUDA"):
                    name = event.name
                    elapsed = event.self_device_time_total
                    kernels[name] = kernels.get(name, 0.) + elapsed
                    family = next((family for family, matches in OPS.items()
                                   if any(token in name.lower() for token in matches)), "other")
                    totals[family] += elapsed
            total = sum(totals.values())
            steps = answer.get("iterations")
            row["profile"] = {"status": "PASS", "top_cuda_kernels_us": sorted(kernels.items(), key=lambda item: item[1],
                                                                           reverse=True)[:10],
                              "family_share": {k: v / total for k, v in totals.items()} if total else {},
                              "host_syncs": syncs, "syncs_per_iteration": syncs / steps if steps else None,
                              "profile_iterations": steps}
        except Exception as error:
            row["profile"] = {"status": "NOT_RUN" if isinstance(error, TimeoutError) else "FAIL",
                              "error": f"{type(error).__name__}: {error}"}
        finally:
            cap(0)
            save(data)
    if case.startswith("approximate:") and time.monotonic() < deadline:
        row["float32"] = smoke(lambda: float32_search(case), deadline)
        save(data)


def compile_comparison(case, device):
    import unittest.mock

    cpu = module_fixture()
    method = case.split(":")[2] if case.startswith("approximate:") else case
    name, helper = cpu.HELPERS[method]
    module = __import__("torchoed." + name, fromlist=[helper])
    _, call = fixture(case, device, 2000)
    eager_seconds, eager = time_call(call, device)
    original = getattr(module, helper)
    compiled = torch.compile(original, mode="default")
    with unittest.mock.patch.object(module, helper, compiled):
        first, _ = time_call(call, device)
        compiled_seconds, answer = time_call(call, device)
    eligible = all("efficiency_bound" in r and "iterations" in r for r in (eager, answer))
    matches = (eligible and eager["iterations"] == answer["iterations"]
               and math.isclose(eager["efficiency_bound"], answer["efficiency_bound"], rel_tol=1e-12))
    return {"status": "PASS" if matches else "NOT_COMPARABLE", "eager_seconds": eager_seconds,
            "compiled_seconds": compiled_seconds, "first_compiled_call_seconds": first,
            "eager": numeric(eager), "compiled": numeric(answer)}


def main():
    data = {"status": "RUNNING", "library_sha": SOURCE, "driver_sha": os.environ["SAE_CANDIDATE_SHA"],
            "device_observed": json.loads(os.environ["SAE_DEVICE_OBSERVED"]),
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "cuda": torch.version.cuda, "threads": torch.get_num_threads()},
            "rows": [], "smoke": {}, "compile": []}
    deadline = time.monotonic() + 6200
    save(data)
    try:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/JohnnyZPiggy/TorchOED.git", str(ROOT)], check=True, timeout=120)
        subprocess.run(["git", "-C", str(ROOT), "checkout", "--detach", SOURCE], check=True, timeout=90)
        sys.path.insert(0, str(ROOT / "src"))
        for name, task in (("pykeops_cuda", keops), ("torch_compile_cuda", lambda: compile_smoke("cuda")),
                           ("torch_compile_cpu", lambda: compile_smoke("cpu"))):
            data["smoke"][name] = smoke(task, deadline)
            save(data)
        for case in CASES:
            if time.monotonic() > deadline - 600:
                data["rows"].append({"case": case, "status": "NOT_RUN", "reason": "cell budget reserved for compilation"})
            else:
                profile(case, data, deadline)
            save(data)
        ranked = sorted(
            (r for r in data["rows"] if "family_share" in r.get("profile", {})),
            key=lambda r: sum(r["profile"]["family_share"].get(k, 0.) for k in ("Gram", "sensitivity/reduction")),
            reverse=True)
        comparisons = [("approximate:D:multiplicative:100000", "cpu"), *[(r["case"], "cuda") for r in ranked[:2]]]
        for case, device in comparisons:
            result = smoke(lambda: compile_comparison(case, device), deadline)
            data["compile"].append({"case": case, "device": device, **result})
            save(data)
        data["status"] = "PASS" if all(r.get("cuda", {}).get("status") == "PASS"
                                       and r.get("cpu", {}).get("status") == "PASS" for r in data["rows"]) else "BLOCKED"
    except Exception as error:
        data.update(status="BLOCKED", error=f"{type(error).__name__}: {error}")
    finally:
        cap(0)
        save(data)


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("path wall limit")))
    main()
