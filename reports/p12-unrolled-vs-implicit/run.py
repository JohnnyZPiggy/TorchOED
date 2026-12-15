"""Measure P12 implicit and unrolled differentiation in isolated CPU processes."""

import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASELINE = "9a33efff05b6518919bef05f3baad8152969ffbf"
DIRECTORY = Path(__file__).resolve().parent
SHAPES = ((50, 3), (1_000, 5), (10_000, 10), (100_000, 10))
STEPS = (100, 1000, 10000)


def cpu_identity():
    if os.name == "nt":
        cmd = ["powershell", "-NoProfile", "-Command",
               "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores | ConvertTo-Json -Compress"]
        cpus = json.loads(subprocess.check_output(cmd, text=True, timeout=10))
        cpus = cpus if isinstance(cpus, list) else [cpus]
        return cpus[0]["Name"], sum(cpu["NumberOfCores"] for cpu in cpus)
    lines = dict(line.split(":", 1) for line in
                 subprocess.check_output(["lscpu"], text=True, timeout=10).splitlines() if ":" in line)
    return lines["Model name"].strip(), int(lines["Core(s) per socket"]) * int(lines["Socket(s)"])


def peak_rss():
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in
                ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "page", "peak_page")]
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters), counters.size
        ):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.peak_rss
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def worker(m, p, method, cores):
    import torch
    import torchoed

    torch.set_num_threads(cores)
    generator = torch.Generator().manual_seed(1736 + m)
    F0 = torch.randn(m, p, generator=generator, dtype=torch.float64)
    F1 = torch.randn(m, p, generator=generator, dtype=torch.float64)
    c = torch.randn(p, generator=generator, dtype=torch.float64)
    c = c / c.norm()

    if method == "gradcheck":
        passed = torch.autograd.gradcheck(lambda F: torchoed.d_optimal_layer(F)["information"],
                                          (F0.requires_grad_(),), raise_exception=False)
        return {"status": "PASS" if passed else "FAIL"}
    if method == "reference":
        def evaluate(theta):
            F = F0 + theta * F1
            w = torchoed.approximate_design(F, "D", tol=1e-13)["weights"]
            return c @ (F.mT @ (w[:, None] * F)) @ c
        h = 1e-6
        return {"status": "PASS", "derivative": ((evaluate(h) - evaluate(-h)) / (2 * h)).item()}

    def measure():
        start = time.perf_counter()
        theta = F0.new_zeros((), requires_grad=True)
        F = F0 + theta * F1
        if method == "implicit":
            result = torchoed.d_optimal_layer(F)
            M = result["information"]
            quality = {"certified": result["certified"]}
        else:
            w = F.new_full((m,), 1 / m)
            for _ in range(int(method)):
                M = F.mT @ (w[:, None] * F)
                d = (torch.linalg.solve(M, F.mT).mT * F).sum(1)
                w = w * d / p
            M = F.mT @ (w[:, None] * F)
            with torch.no_grad():
                d = (torch.linalg.solve(M, F.mT).mT * F).sum(1)
                quality = {"efficiency_bound": (p / d.max()).item()}
        value = c @ M @ c
        forward_end = time.perf_counter()
        derivative = torch.autograd.grad(value, theta)[0].item() if value.requires_grad else None
        return derivative, forward_end - start, time.perf_counter() - forward_end, quality

    measure()
    samples = [measure() for _ in range(3)]
    derivative, _, _, quality = samples[-1]
    return {"status": "PASS" if derivative is not None else "UNCERTIFIED", "derivative": derivative,
            "forward_s": statistics.median(row[1] for row in samples),
            "backward_s": statistics.median(row[2] for row in samples), "peak_rss": peak_rss(),
            **quality}


def controller(wall_limit):
    import torch

    start = time.monotonic()
    cpu, cores = cpu_identity()
    result = {"environment": {"cpu": cpu, "physical_cores": cores, "logical_cpus": os.cpu_count(),
                              "os": platform.platform(), "python": platform.python_version(),
                              "torch": torch.__version__, "main_sha": BASELINE},
              "rows": []}

    def run(m, p, method, budget):
        remaining = min(budget, wall_limit - (time.monotonic() - start))
        if remaining <= 0:
            return {"status": "NOT_RUN", "reason": "aggregate wall limit"}
        try:
            stdout = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--worker",
                                              str(m), str(p), str(method), str(cores)],
                                             timeout=remaining, text=True, stderr=subprocess.PIPE)
            return json.loads(stdout)
        except subprocess.TimeoutExpired:
            return {"status": "NOT_RUN", "reason": f"{remaining:.1f} s subprocess limit"}
        except subprocess.CalledProcessError as error:
            return {"status": "FAIL", "reason": error.stderr.strip().splitlines()[-1]}

    def checkpoint():
        result["wall_seconds"] = time.monotonic() - start
        (DIRECTORY / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    result["gradcheck"] = run(12, 3, "gradcheck", 90)
    for m, p in SHAPES:
        reference = run(m, p, "reference", 225)
        for method in ("implicit", *STEPS):
            # Saved solve, elementwise operands, and weights dominate per-step tensor storage.
            estimated = 8 * method * (3 * m * p + 4 * m + 2 * p * p) if isinstance(method, int) else 0
            if estimated > 8_000_000_000:
                row = {"status": "SKIPPED", "estimated_bytes": estimated}
            else:
                row = run(m, p, method, 540 if m == 100_000 and method == "implicit" else 135)
            derivative = row.get("derivative")
            exact = reference.get("derivative")
            if derivative is not None and exact is not None and exact != 0:
                row["relative_error"] = abs(derivative - exact) / abs(exact)
            result["rows"].append({"m": m, "p": p, "method": method, "reference": reference, **row})
            checkpoint()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=4, metavar=("M", "P", "METHOD", "CORES"))
    parser.add_argument("--wall-limit", type=float, default=1760)
    args = parser.parse_args()
    if args.worker:
        m, p, method, cores = args.worker
        print(json.dumps(worker(int(m), int(p), method, int(cores))))
    else:
        controller(args.wall_limit)
