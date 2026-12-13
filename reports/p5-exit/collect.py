"""Copy committed P5 measurements and comparison records without running solvers."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = "16380ad75b0798b7add96af1175a8ad3cad86710"
SCREEN_3 = "3b8d4b95b499e2a5b0581e658f51ed9907a51d47"
SOURCES = (
    "approx-curves-gpu", "approx-curves-gpu-run2", "approx-curves-gpu-run3",
    "approx-curves-gpu-run4", "away-1e7-gpu", "multiplicative-gpu",
    "screen-gpu", "screen-gpu-2", "screen-gpu-3", "fp32-approx-gpu",
    "fp32-approx-gpu/run7",
    "fp32-approx-gpu/run16", "e-optimal-gpu", "e-optimal-adaptive-gpu",
    "e-optimal-entropic-gpu", "e-optimal-cpu",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def collect():
    measurements, sources = [], {}
    for name in SOURCES:
        path = f"reports/p5-{name}/results.json"
        ref = SCREEN_3 if name == "screen-gpu-3" else BASE
        commit = git("log", "-1", "--format=%H", ref, "--", path).decode().strip()
        data = json.loads(git("show", f"{commit}:{path}"))
        environment = data.get("environment", {})
        observed = data.get("device_observed", {})
        gpu = environment.get("gpu_model") or observed.get("name") or observed.get("torch", {}).get("name")
        comparisons = data.get("comparisons", [])
        direct = {tuple(c["row"]): c.get("passed") for c in comparisons if c.get("kind") == "device"}
        certificates = {
            (c.get("m"), c.get("seed"), c.get("criterion"), c.get("method")): c["both_bounds_met"]
            for c in data.get("device_agreements", []) if "both_bounds_met" in c
        }
        sources[name] = {
            "path": path, "commit": commit, "status": data.get("status"),
            "environment": environment or {k: data.get(k) for k in ("python", "torch", "cpu_model")},
            "gpu_model": gpu, "remaining_environment": data.get("remaining_environment"),
            "solver_tolerance": data.get("tol"),
            "comparisons": {k: data[k] for k in (
                "device_agreements", "method_agreements", "screen_agreements",
                "pair_comparisons", "comparisons", "method_comparisons",
            ) if k in data},
        }
        for index, row in enumerate(data["rows"]):
            m = row.get("m", row.get("N"))
            seed, criterion, method = (row.get(k) for k in ("seed", "criterion", "method"))
            screen, device = row.get("screen_every"), row.get("device")
            run = row.get("run")
            host_gpu = gpu
            host_cpu = environment.get("cpu", data.get("cpu_model"))
            if name == "screen-gpu-3" and run == 3:
                host_gpu = data["remaining_environment"]["gpu"]
                host_cpu = None
            if row.get("status") == "NOT_RUN" and run is None and name == "screen-gpu-3":
                host_gpu = host_cpu = None
            key = (m, seed, criterion, method, screen, device)
            measurements.append({
                "criterion": criterion, "method": method, "m": m, "device": device,
                "gpu_model": host_gpu, "host_cpu": host_cpu, "run": run, "source": name,
                "source_path": path, "source_commit": commit, "source_row_index": index,
                "seed": seed, "model": row.get("model"), "screen_every": screen,
                "seconds": row.get("seconds"), "efficiency_bound": row.get("efficiency_bound"),
                "value": row.get("value"), "status": row.get("status"), "reason": row.get("reason"),
                "error": row.get("error"),
                "float64_cpu_agreement": direct.get(key),
                "both_device_bounds_met": certificates.get(key[:4]),
                "precision_path": row.get("path"),
                "search_seconds": row.get("search_seconds"),
                "reverification_seconds": row.get("reverification_seconds"),
                "warm_finish_seconds": row.get("warm_finish_seconds"),
            })
    return {"sources": sources, "measurements": measurements}


if __name__ == "__main__":
    output = json.dumps(collect(), indent=2, ensure_ascii=False, allow_nan=False)
    Path(__file__).with_name("curves.json").write_text(output + "\n", encoding="utf-8", newline="\n")
