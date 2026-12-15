"""P11 W74-W75 remaining CUDA/CPU profile rows with per-row subprocesses and RSS telemetry (#1705)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import threading
import time

import torch

OPS = {
    "Gram": ("aten::mm", "aten::bmm", "aten::matmul", "gemm", "gemv"),
    "factorization/solve": ("cholesky", "trsm", "linalg_solve", "eigh", "potrf"),
    "sensitivity/reduction": ("aten::square", "aten::sum", "aten::amax", "reduce"),
    "top-k": ("aten::sort", "aten::topk", "radixsort"),
    "projection": ("aten::cumsum", "aten::clamp", "scan"),
}

GROUPS = {
    "f32": [
        "f32:D:multiplicative:100000",
        "f32:D:away:100000",
        "f32:D:multiplicative:1000000",
        "f32:D:away:1000000",
    ],
    "a1m_maximin": [
        "approximate:A:multiplicative:1000000",
        "approximate:A:away:1000000",
        "approximate:A:mirror:1000000",
        "approximate:A:pdhg:1000000",
        "maximin:interior:200:1000:2",
        "maximin:interior:200:4000:2",
        "maximin:fw:200:1000:2",
        "maximin:fw:8:2000:6",
    ],
    "rest_compile": [
        "exchange",
        "sensor",
        "subset",
        "compile:D:pdhg:100000",
        "compile:A:pdhg:100000",
    ],
}


def peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def time_call(call, device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = call()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0, out


def numeric(answer: dict) -> dict:
    keys = ("value", "objective", "efficiency_bound", "ratio_bound", "worst_efficiency_lower", "iterations")
    return {k: float(answer[k]) for k in keys if k in answer and answer[k] is not None}


def build_case(case: str, device: str, max_iter: int, gram: str = "float64"):
    import torchoed as oed

    rng = torch.Generator().manual_seed(1703)

    def feat(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=rng).to(device)

    if case.startswith("approximate:") or case.startswith("f32:") or case.startswith("compile:"):
        _, crit, method, size = case.split(":")
        F = feat(int(size), 10)
        return list(F.shape), lambda: oed.approximate_design(
            F, crit, method=method, tol=1e-6, max_iter=max_iter, gram=gram
        )
    if case.startswith("maximin:"):
        _, method_tag, K, m, p = case.split(":")
        method = "interior" if method_tag == "interior" else "frank_wolfe"
        K, m, p = int(K), int(m), int(p)
        if p == 2:
            x = torch.linspace(0.0, 1.0, m, dtype=torch.float64)
            b = torch.logspace(0.0, 0.7, K, dtype=torch.float64)
            F = torch.stack([torch.exp(-b[:, None] * x), -x * torch.exp(-b[:, None] * x)], dim=-1).to(device)
        else:
            F = feat(K, m, p)
        return list(F.shape), lambda: oed.maximin_design(F, "D", method=method, tol=1e-6, max_iter=max_iter)
    if case == "exchange":
        x = torch.cartesian_prod(*[torch.linspace(-1, 1, 9, dtype=torch.float64)] * 4).to(device)
        cols = [x[:, i] * x[:, j] for i in range(4) for j in range(i + 1, 4)]
        F = torch.column_stack((torch.ones_like(x[:, 0]), x, x.square(), *cols))
        return list(F.shape), lambda: oed.optimal_design(F, 30, generator=torch.Generator().manual_seed(1703))
    if case == "sensor":
        G = feat(2000, 500)
        K = G @ G.mT / 500.0
        return list(G.shape), lambda: oed.sensor_placement(K, k=20)
    if case == "subset":
        F = feat(100_000, 32)
        return list(F.shape), lambda: oed.select_subset(F, k=100)
    raise ValueError(f"Unknown case {case}")


def run_device_op(case: str, device: str, max_iter: int, gram: str = "float64") -> dict:
    try:
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.backends.cuda.matmul.allow_tf32 = False
        shape, call = build_case(case, device, max_iter, gram=gram)
        sec, ans = time_call(call, device)
        res = {
            "status": "PASS",
            "shape": shape,
            "seconds": sec,
            "peak_rss_bytes": peak_rss_bytes(),
            **numeric(ans),
        }
        if device == "cuda":
            res["peak_cuda_bytes"] = int(torch.cuda.max_memory_allocated())
        return res
    except Exception as exc:
        return {
            "status": "NOT_RUN" if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)) else "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "peak_rss_bytes": peak_rss_bytes(),
        }


def run_profiler_op(case: str, prof_iters: int = 30) -> dict:
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _, call = build_case(case, "cuda", prof_iters)
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts, record_shapes=False) as prof:
            _, ans = time_call(call, "cuda")
        events = prof.events()
        totals = {k: 0.0 for k in OPS}
        totals["other"] = 0.0
        kernels: dict[str, float] = {}
        syncs = sum(e.name in ("aten::item", "aten::_local_scalar_dense") for e in events)
        for e in events:
            if str(e.device_type).endswith("CUDA"):
                t = float(e.self_device_time_total)
                kernels[e.name] = kernels.get(e.name, 0.0) + t
                fam = next((f for f, pats in OPS.items() if any(p in e.name.lower() for p in pats)), "other")
                totals[fam] += t
        tot = sum(totals.values()) or 1.0
        iters = max(1.0, float(ans.get("iterations", 1)))
        top10 = sorted(kernels.items(), key=lambda kv: -kv[1])[:10]
        return {
            "status": "PASS",
            "profiled_iterations": int(ans.get("iterations", 0)),
            "family_shares_pct": {k: round(100.0 * v / tot, 2) for k, v in totals.items()},
            "sync_count": int(syncs),
            "syncs_per_iter": round(syncs / iters, 3),
            "top10_cuda_kernels_us": [{"name": n, "self_cuda_us": round(v, 2)} for n, v in top10],
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_rss_bytes": peak_rss_bytes(),
        }
    except Exception as exc:
        return {"status": "NOT_RUN", "error": f"{type(exc).__name__}: {exc}", "peak_rss_bytes": peak_rss_bytes()}


def run_compile_op(case: str) -> dict:
    import torchoed as oed

    _, crit, method, size = case.split(":")
    F = torch.randn((int(size), 10), dtype=torch.float64, generator=torch.Generator().manual_seed(1703)).cuda()
    try:
        torch.cuda.reset_peak_memory_stats()
        t_eager, r_eager = time_call(
            lambda: oed.approximate_design(F, crit, method=method, tol=1e-6, max_iter=2000), "cuda"
        )
        eager_peak = int(torch.cuda.max_memory_allocated())
        compiled = torch.compile(
            lambda x: oed.approximate_design(x, crit, method=method, tol=1e-6, max_iter=2000),
            mode="default",
        )
        # Warmup + compile
        t_warm, _ = time_call(lambda: compiled(F), "cuda")
        torch.cuda.reset_peak_memory_stats()
        t_comp, r_comp = time_call(lambda: compiled(F), "cuda")
        comp_peak = int(torch.cuda.max_memory_allocated())
        val_diff = abs(float(r_eager["value"]) - float(r_comp["value"]))
        equal = val_diff <= 1e-6 * max(1.0, abs(float(r_eager["value"])))
        return {
            "status": "PASS" if equal else "NOT_COMPARABLE",
            "shape": [int(size), 10],
            "eager_seconds": t_eager,
            "compile_warmup_seconds": t_warm,
            "compiled_seconds": t_comp,
            "speedup": round(t_eager / t_comp, 3) if equal and t_comp > 0 else None,
            "eager_peak_cuda_bytes": eager_peak,
            "compiled_peak_cuda_bytes": comp_peak,
            "eager": numeric(r_eager),
            "compiled": numeric(r_comp),
            "value_abs_diff": val_diff,
            "peak_rss_bytes": peak_rss_bytes(),
        }
    except Exception as exc:
        return {"status": "NOT_COMPARABLE", "error": f"{type(exc).__name__}: {exc}", "peak_rss_bytes": peak_rss_bytes()}


def worker_main(args: argparse.Namespace) -> None:
    if args.mode == "device":
        out = run_device_op(args.case, args.device, args.max_iter, gram=args.gram)
    elif args.mode == "profiler":
        out = run_profiler_op(args.case, prof_iters=args.max_iter)
    elif args.mode == "compile":
        out = run_compile_op(args.case)
    else:
        raise ValueError(args.mode)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def spawn_worker(cmd_args: list[str], tmp_out: Path, timeout_s: int) -> dict:
    if tmp_out.exists():
        tmp_out.unlink()
    try:
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", *cmd_args, "--out", str(tmp_out)],
            timeout=timeout_s,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and tmp_out.exists():
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        return {"status": "NOT_RUN", "error": f"exit={proc.returncode} stderr={proc.stderr.strip()[-400:]}"}
    except subprocess.TimeoutExpired:
        return {"status": "NOT_RUN", "error": f"TimeoutExpired after {timeout_s}s"}


def env_info(source_sha: str) -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    drv = ""
    try:
        drv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "source_sha": source_sha,
        "gpu": gpu,
        "nvidia_smi": drv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cpu": platform.processor(),
        "cpu_threads": torch.get_num_threads(),
        "host_cpus": os.cpu_count(),
    }


def save_json(path: Path, data: dict) -> None:
    raw = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest() + "\n", encoding="utf-8")


def driver_main(args: argparse.Namespace) -> None:
    out_path = Path(args.results)
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {"environment": env_info(args.source_sha), "rows": {}}

    stop_hb = threading.Event()
    t_start = time.monotonic()

    def heartbeat():
        while not stop_hb.wait(60.0):
            vram = int(torch.cuda.memory_allocated() / 1e6) if torch.cuda.is_available() else 0
            rss = int(peak_rss_bytes() / 1e6)
            print(f"[hb] elapsed={time.monotonic()-t_start:.0f}s rss={rss}MB vram={vram}MB", flush=True)

    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    tmp_out = out_path.parent / "_worker_out.json"
    try:
        cases = GROUPS[args.group] if args.group != "all" else [c for g in GROUPS.values() for c in g]
        for case in cases:
            print(f"[start] {case}", flush=True)
            t0 = time.monotonic()
            if case.startswith("f32:"):
                row = {"case": case}
                for gram in ("float32", "float64"):
                    for dev in ("cuda", "cpu"):
                        row[f"{dev}_{gram}"] = spawn_worker(
                            ["--mode", "device", "--case", case, "--device", dev, "--max-iter", "2000", "--gram", gram],
                            tmp_out,
                            timeout_s=150,
                        )
                if row["cuda_float64"]["status"] == "PASS" and row["cuda_float32"]["status"] == "PASS":
                    row["cuda_f64_over_f32"] = round(row["cuda_float64"]["seconds"] / row["cuda_float32"]["seconds"], 3)
                if row["cpu_float64"]["status"] == "PASS" and row["cpu_float32"]["status"] == "PASS":
                    row["cpu_f64_over_f32"] = round(row["cpu_float64"]["seconds"] / row["cpu_float32"]["seconds"], 3)
                data["rows"][case] = row
            elif case.startswith("compile:"):
                data["rows"][case] = {"case": case, **spawn_worker(["--mode", "compile", "--case", case], tmp_out, timeout_s=180)}
            else:
                max_it = 2000 if not case.startswith("maximin:interior") else 200
                row = {"case": case}
                for dev in ("cuda", "cpu"):
                    row[dev] = spawn_worker(
                        ["--mode", "device", "--case", case, "--device", dev, "--max-iter", str(max_it)],
                        tmp_out,
                        timeout_s=150,
                    )
                if row["cuda"]["status"] == "PASS" and row["cpu"]["status"] == "PASS":
                    row["cpu_over_cuda"] = round(row["cpu"]["seconds"] / row["cuda"]["seconds"], 3)
                if row["cuda"]["status"] == "PASS" and not case.startswith("maximin:fw:200"):
                    prof_it = 30 if case.startswith("approximate:") else 20
                    row["cuda_profiler"] = spawn_worker(
                        ["--mode", "profiler", "--case", case, "--max-iter", str(prof_it)],
                        tmp_out,
                        timeout_s=120,
                    )
                data["rows"][case] = row
            save_json(out_path, data)
            print(f"[done] {case} in {time.monotonic()-t0:.1f}s", flush=True)
    finally:
        stop_hb.set()
        if tmp_out.exists():
            tmp_out.unlink()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--mode", default="device")
    p.add_argument("--case", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gram", default="float64")
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--out", default="/content/worker.json")
    p.add_argument("--group", default="all")
    p.add_argument("--results", default="/content/results.json")
    p.add_argument("--source-sha", default="33a18a8be7969aea0e628a75183a8a31c334b929")
    args = p.parse_args()
    if args.worker:
        worker_main(args)
    else:
        driver_main(args)


if __name__ == "__main__":
    main()
