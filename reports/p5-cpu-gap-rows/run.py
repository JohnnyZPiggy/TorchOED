"""Run the three P5 CPU-only mirror gaps under independent wall limits."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from torchoed import approximate_design

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = (("D", 0), ("A", 0), ("A", 10))


def peak_rss():
    if sys.platform != "win32":
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (field, ctypes.c_size_t) for field in
            ("peak", "current", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    query.restype = wintypes.BOOL
    if not query(current(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.peak


def worker(criterion, screen):
    F = torch.randn(1_000_000, 10, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    baseline = peak_rss()
    start = time.perf_counter()
    answer = approximate_design(F, criterion, method="mirror", screen_every=screen, tol=1e-4, max_iter=20_000)
    return dict(status="MEASURED", seconds=time.perf_counter() - start, iterations=answer["iterations"],
                value=float(answer["value"]), efficiency_bound=float(answer["efficiency_bound"]),
                peak_rss_increase_bytes=peak_rss() - baseline)


def run_one(cores, criterion, screen):
    args = [sys.executable, __file__, "--cores", str(cores), "--worker", criterion, str(screen)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        try:
            out, err = proc.communicate(timeout=540)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], timeout=10, capture_output=True)
            else:
                proc.kill()
            return dict(status="NOT_RUN", reason="CPU cap 9 min")
        if proc.returncode:
            return dict(status="BLOCKED", reason=err.strip().splitlines()[-1])
    return json.loads(out.strip().splitlines()[-1])


def render(data):
    env = data["environment"]
    rows = data["rows"]
    lines = ["# P5 CPU mirror gap measurements", "",
             f"{env['cpu']}; {env['cores']} physical cores and torch threads; {env['os']}; "
             f"Python {env['python']}; torch {env['torch']}; main `{env['main_sha']}`.", "",
             f"Run `python reports/p5-cpu-gap-rows/run.py --cores {env['cores']} --cpu \"{env['cpu']}\" "
             f"--main-sha {env['main_sha']}` with TorchOED importable.",
             f"RSS increase is the difference of process peaks before and after the timed call ({env['rss']}). "
             f"Three subprocesses, no warm-up; overall wall {data['total_seconds']:.3f} s.", "",
             "The A rows use current main with §243. The frozen CUDA rows used a different library SHA.", "",
             "| Criterion | Screen interval | Status | Seconds | Iterations | Value | Efficiency bound | RSS increase bytes |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        fields = [row["criterion"], row["screen_every"], f"{row['status']} ({row['reason']})" if "reason" in row else row["status"],
                  *(row.get(field, "—") for field in ("seconds", "iterations", "value", "efficiency_bound",
                                                      "peak_rss_increase_bytes"))]
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    lines += ["", "## Comparison with committed CUDA evidence", "",
              "| Row | CPU value | CUDA value | Relative value delta | CPU bound | CUDA bound |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in data["comparisons"]:
        fields = (row[key] if row[key] is not None else "—" for key in
                  ("case", "cpu_value", "cuda_value", "relative_value_delta", "cpu_bound", "cuda_bound"))
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    lines += ["", "CUDA source: [P5 screening run 3](../p5-screen-gpu-3/results.json). "
              "The D CUDA row used a Tesla T4 and took 992.35 s.", ""]
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run(args):
    start = time.perf_counter()
    source = json.loads((ROOT / "reports/p5-screen-gpu-3/results.json").read_bytes())
    data = {"environment": {"cpu": args.cpu, "cores": args.cores, "os": platform.platform(),
                             "python": platform.python_version(), "torch": torch.__version__,
                             "main_sha": args.main_sha, "rss": "peak working set" if sys.platform == "win32" else "peak RSS"},
            "rows": [], "comparisons": []}
    for criterion, screen in CASES:
        row = dict(criterion=criterion, screen_every=screen, **run_one(args.cores, criterion, screen))
        data["rows"].append(row)
        gpu = next((r for r in source["rows"] if r["criterion"] == criterion and r["method"] == "mirror"
                    and r["m"] == 1_000_000 and r["seed"] == 0 and r["device"] == "cuda"
                    and r["screen_every"] == screen and r["status"] == "PASS"), {})
        cpu_value, cuda_value = row.get("value"), gpu.get("value")
        data["comparisons"].append(dict(case=f"{criterion} / screen {screen}", cpu_value=cpu_value,
            cuda_value=cuda_value if cuda_value is not None else "NOT_RUN", cpu_bound=row.get("efficiency_bound"),
            cuda_bound=gpu.get("efficiency_bound"),
            relative_value_delta=abs(cpu_value - cuda_value) / abs(cuda_value)
            if cpu_value is not None and cuda_value else None))
        data["total_seconds"] = time.perf_counter() - start
        (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(criterion, screen, row["status"], flush=True)
    render(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--cpu")
    parser.add_argument("--main-sha")
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(args.cores)
    if args.worker:
        print(json.dumps(worker(args.worker[0], int(args.worker[1]))))
    else:
        run(args)
