"""S1-M2 CUDA maximin I: windowed op profile outside _maximin_locals (#2357)."""
from __future__ import annotations
import argparse, importlib.util, json, platform, subprocess, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from benchmarks.s1.cases import digest, load_case
from torchoed import maximin_design
import torchoed.certificates.robust as rob_mod
import torchoed.solvers.interior_point as ip_mod
import torchoed.solvers.maximin as max_mod

_spec = importlib.util.spec_from_file_location("s2347", REPO / "reports/s1-cuda-i-seeded-profile/run.py")
_s2347 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s2347)
SYNC_OPS = ("cudaStreamSynchronize", "aten::item", "aten::_local_scalar_dense")


def _wrap_stats(mod, attr: str, stats: dict, split_site: bool = False):
    orig = getattr(mod, attr)
    def wrapped(*args, **kwargs):
        site = (f"{attr}_round_loop" if sys._getframe(1).f_lineno < 240 else f"{attr}_final") if split_site else attr
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = orig(*args, **kwargs)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        for key in ((site, attr) if split_site else (attr,)):
            e = stats.setdefault(key, {"calls": 0, "total_s": 0.0})
            e["calls"] += 1; e["total_s"] += dt
        return out
    setattr(mod, attr, wrapped)
    return orig


def _run_timed(F_dev, B_dev) -> dict:
    stats: dict[str, dict] = {}
    targets = [
        (max_mod, "_maximin_locals", False), (max_mod, "_maximin_interior", False),
        (ip_mod, "_maximin_ratio_certified_i", True), (ip_mod, "_maximin_screen_i", False),
        (ip_mod, "_maximin_screen_lev", False), (rob_mod, "_assemble_information_explicit", False),
    ]
    saved = [(m, a, _wrap_stats(m, a, stats, sp)) for m, a, sp in targets]
    try:
        torch.cuda.synchronize(); c0, t0 = time.process_time(), time.perf_counter()
        res = maximin_design(F_dev, "I", B=B_dev, method="interior", screen=True)
        torch.cuda.synchronize(); wall_s, cpu_s = time.perf_counter() - t0, time.process_time() - c0
    finally:
        for m, a, orig in saved: setattr(m, a, orig)
    for v in stats.values(): v["mean_s"] = v["total_s"] / v["calls"] if v["calls"] else 0.0
    return {
        "wall_s": wall_s, "cpu_s": cpu_s, "stats": stats, "reason": str(res["reason"]),
        "iterations": int(res["iterations"]), "screened": int(res.get("screened", 0)),
        "ratio_bound_certified": float(res.get("ratio_bound_certified", res["ratio_bound"])),
        "worst_efficiency_lower": float(res["worst_efficiency_lower"]),
    }


def _run_profile(F_dev, B_dev) -> dict:
    orig, steps = max_mod._maximin_interior, 0
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    sched = torch.profiler.schedule(wait=3, warmup=1, active=2)
    try:
        with torch.profiler.profile(activities=acts, schedule=sched, record_shapes=False) as prof:
            def wrapped(*args, **kwargs):
                nonlocal steps
                out = orig(*args, **kwargs); steps += 1; prof.step(); return out
            max_mod._maximin_interior = wrapped
            try:
                maximin_design(F_dev, "I", B=B_dev, method="interior", screen=True)
                torch.cuda.synchronize()
            finally: max_mod._maximin_interior = orig
        avgs = prof.key_averages()
        total_self_cpu_ms = sum(e.self_cpu_time_total for e in avgs) / 1000.0
        sync = {k: {"calls": 0, "self_cpu_ms": 0.0, "total_cpu_ms": 0.0} for k in SYNC_OPS}
        for e in avgs:
            if e.key in sync:
                sync[e.key] = {"calls": int(e.count), "self_cpu_ms": e.self_cpu_time_total / 1000.0, "total_cpu_ms": e.cpu_time_total / 1000.0}
        sync_self = sum(v["self_cpu_ms"] for v in sync.values())
        return {
            "status": "OK", "step_wrapper": "torchoed.solvers.maximin._maximin_interior", "steps": steps,
            "total_self_cpu_ms": total_self_cpu_ms, "sync_ops": sync,
            "sync_self_cpu_ms": sync_self, "sync_self_cpu_share": sync_self / total_self_cpu_ms if total_self_cpu_ms else 0.0,
            "top_self_cuda": _s2347._top_ops(prof, "self_cuda_time_total", 15),
            "top_self_cpu": _s2347._top_ops(prof, "self_cpu_time_total", 15),
        }
    except Exception as exc:
        return {"status": "NOT_RUN", "error": f"{type(exc).__name__}: {exc}", "steps": steps}


def _main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"
    F_m1 = load_case("S1-M1")
    maximin_design(F_m1.cuda(), "I", B=_s2347._make_B(F_m1.shape[0], torch.device("cuda")), method="interior", screen=True)
    torch.cuda.synchronize()
    F_m2 = load_case("S1-M2")
    F_dev, B_dev = F_m2.cuda(), _s2347._make_B(F_m2.shape[0], torch.device("cuda"))
    chk = subprocess.check_output([sys.executable, "benchmarks/s1/cases.py", "--check"], cwd=REPO).decode().strip()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    drv = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]).decode().strip()
    out = {"sha": sha, "s1_check": chk, "input_sha256": digest(F_m2), "nvidia_smi": drv,
           "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "timed": _run_timed(F_dev, B_dev), "profile": _run_profile(F_dev, B_dev)}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    t, p = out["timed"], out["profile"]
    print(f"DONE wall={t['wall_s']:.3f}s cpu={t['cpu_s']:.3f}s it={t['iterations']} prof={p['status']} steps={p.get('steps')}", flush=True)


if __name__ == "__main__":
    _main()
