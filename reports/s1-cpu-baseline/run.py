"""Phase S RQ3 / W26 frozen same-host CPU baseline (#2014)."""
from __future__ import annotations
import ctypes, json, os, platform, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT, OUT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
CALL_CAP, SESSION_BUDGET, KEPT_SHA = 300.0, 1800.0, "a61695808007c3c03dec2d8b195e4b49c5fd8ecc"
KEPT_ROWS = [
    dict(row_id="W1:float64:8t", workload="W1", gram="float64", threads=8, protocol="warmup1+5", status="PASS", median_s=48.889, min_s=47.561, iterations=19508, reason="certified", certificate=0.9999991, library_sha=KEPT_SHA),
    dict(row_id="W1:float32:8t", workload="W1", gram="float32", threads=8, protocol="warmup1+5", status="PASS", median_s=50.312, min_s=49.880, iterations=19508, reason="certified", certificate=0.9999991, library_sha=KEPT_SHA),
    dict(row_id="W2:float64:8t", workload="W2", gram="float64", threads=8, protocol="warmup1+5", status="PASS", median_s=198.170, min_s=194.798, iterations=23426, reason="certified", certificate=0.9999990, library_sha=KEPT_SHA),
    dict(row_id="W2:float32:8t", workload="W2", gram="float32", threads=8, protocol="warmup1+5", status="FAIL", reason="ValueError: float32 Gram requires multiplicative or away D, or multiplicative A, 2D F, B is None and no screening", library_sha=KEPT_SHA),
]
SESSIONS = {
    "A": [("W3", "float64", 8), ("W3", "float32", 8), ("W4", "float64", 8), ("W5", "float64", 8)],
    "B": [("W1", "float64", 1), ("W1", "float32", 1), ("W4", "float64", 1), ("W5", "float64", 1), ("W3", "float64", 1), ("W3", "float32", 1)],
}

def _rss_bytes() -> int:
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong)] + [(f"f{i}", ctypes.c_size_t) for i in range(8)]
        p = PMC(cb=ctypes.sizeof(PMC))
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), p.cb)
        return int(p.f0)
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)

def _run_worker(wl: str, gram: str, threads: int, reps: int) -> None:
    import torch
    from torchoed import approximate_design, kiefer_design, maximin_design
    torch.set_num_threads(threads)
    if wl in ("W1", "W2"):
        u = 2.0 * torch.rand((100_000, 3), generator=torch.Generator().manual_seed(0), dtype=torch.float64) - 1.0
        x1, x2, x3 = u[:, 0], u[:, 1], u[:, 2]
        F = torch.stack((torch.ones_like(x1), x1, x2, x3, x1**2, x2**2, x3**2, x1 * x2, x1 * x3, x2 * x3), -1)
        crit, tol = ("D" if wl == "W1" else "A"), 1e-6
        call = lambda: approximate_design(F, crit, tol=tol, method="away", gram=gram)
    elif wl == "W3":
        F, tol = torch.randn((100_000, 20), generator=torch.Generator().manual_seed(1), dtype=torch.float64), 1e-6
        call = lambda: approximate_design(F, "D", tol=tol, method="multiplicative", gram=gram)
    elif wl == "W4":
        x, b = torch.linspace(0.0, 1.0, 10_001, dtype=torch.float64), torch.linspace(1.0, 5.0, 60, dtype=torch.float64)[:, None]
        e = torch.exp(-b * x[None, :])
        F, tol = torch.stack((e, -x[None, :] * e), -1), 1e-6
        call = lambda: maximin_design(F, "D", method="interior")
    else:
        x = torch.arange(401, dtype=torch.float64) / 400.0
        F, tol = torch.stack((torch.ones_like(x), x, x**2), -1), 1e-8
        call = lambda: kiefer_design(F, -2.0, tol=tol)
    rss0, times, ok, last = _rss_bytes(), [], True, None
    try:
        for i in range(1 + reps):
            wd = threading.Timer(CALL_CAP, os._exit, (124,))
            wd.daemon = True
            wd.start()
            t0 = time.perf_counter()
            res = call()
            dt = time.perf_counter() - t0
            wd.cancel()
            cert = float(res["ratio_bound"] if wl == "W4" else res["efficiency_bound"])
            ok = ok and (cert >= 1.0 - tol)
            last = (int(res["iterations"]), str(res.get("reason", "certified" if cert >= 1.0 - tol else "not_certified")), cert)
            if i > 0:
                times.append(dt)
    except Exception as exc:
        print(json.dumps(dict(status="FAIL", reason=f"{type(exc).__name__}: {exc}")))
        return
    rss_inc = round(max(0, _rss_bytes() - rss0) / (1024 * 1024), 2)
    print(json.dumps(dict(status="PASS" if ok else "FAIL", median_s=round(statistics.median(times), 4), min_s=round(min(times), 4),
                          reps_s=[round(t, 4) for t in times], peak_rss_inc_mb=rss_inc, iterations=last[0], reason=last[1], certificate=last[2])))

def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        _run_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        return
    session = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == "--session" else "A"
    import torch
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    path = OUT / "results.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(
        cpu="AMD Ryzen 7 4800H with Radeon Graphics", logical_cores=os.cpu_count(), os=platform.platform(),
        python=platform.python_version(), torch=torch.__version__, library_sha=sha,
        command=r".venv\Scripts\python.exe reports/s1-cpu-baseline/run.py --session A && --session B",
        sessions={}, rows=list(KEPT_ROWS),
    )
    by_id, t_sess = {r["row_id"]: r for r in data["rows"]}, time.monotonic()
    for wl, gram, th in SESSIONS[session]:
        rid, rem = f"{wl}:{gram}:{th}t", SESSION_BUDGET - (time.monotonic() - t_sess)
        if rem <= 5.0:
            by_id[rid] = dict(row_id=rid, workload=wl, gram=gram, threads=th, protocol="warmup1+3", status="NOT_RUN", reason="session budget")
            continue
        env, t0 = {**os.environ, "OMP_NUM_THREADS": str(th), "MKL_NUM_THREADS": str(th)}, time.monotonic()
        try:
            p = subprocess.run([sys.executable, __file__, "--worker", wl, gram, str(th), "3"], capture_output=True, text=True, timeout=rem, env=env)
            el = round(time.monotonic() - t0, 2)
            r = (json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip()
                 else dict(status="NOT_RUN", reason=f"call cap {CALL_CAP:.0f}s exceeded", elapsed_s=el) if p.returncode == 124
                 else dict(status="FAIL", reason=(p.stderr.strip() or f"rc={p.returncode}")[-200:], elapsed_s=el))
        except subprocess.TimeoutExpired:
            r = dict(status="NOT_RUN", reason="session budget", elapsed_s=round(time.monotonic() - t0, 2))
        by_id[rid] = dict(row_id=rid, workload=wl, gram=gram, threads=th, protocol="warmup1+3", library_sha=sha, **r)
    if session == "B":
        for g, note in (("float64", "expected > 300 s per call at 1t (198.2 s at 8t)"), ("float32", "expected > 300 s per call at 1t; gram='float32' unsupported for away A")):
            by_id[f"W2:{g}:1t"] = dict(row_id=f"W2:{g}:1t", workload="W2", gram=g, threads=1, protocol="warmup1+3", status="NOT_RUN", reason=note)
    data["sessions"][session] = dict(wall_s=round(time.monotonic() - t_sess, 2), library_sha=sha)
    data["rows"] = list(by_id.values())
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

if __name__ == "__main__":
    main()
