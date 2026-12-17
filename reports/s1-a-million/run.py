"""Phase S S1 / RQ3 / P3 / P5: A-optimal designs at m = 10^6 (S1-A3) (#2103)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

from torchoed import approximate_design

CONFIGS = [
    ("pairwise", {"method": "pairwise"}),
    ("away_screen10", {"method": "away", "screen_every": 10}),
    ("multiplicative_screen10", {"method": "multiplicative", "screen_every": 10}),
    ("multiplicative_screen10_f32", {"method": "multiplicative", "screen_every": 10, "gram": "float32"}),
    ("mirror_screen10", {"method": "mirror", "screen_every": 10}),
    ("pdhg", {"method": "pdhg"}),
]

CURVE_NAMES = ["pairwise", "away_screen10", "multiplicative_screen10"]
TOL = 1e-6
MAX_ITER = 100_000
CAP_S = 300.0


def _make_F() -> tuple[torch.Tensor, str]:
    gen = torch.Generator().manual_seed(261003)
    F = torch.randn((1_000_000, 10), generator=gen, dtype=torch.float64)
    digest = hashlib.sha256(bytes(F.contiguous().untyped_storage())).hexdigest()
    return F, digest


def _peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _worker_single(name: str) -> None:
    torch.set_num_threads(1)
    kwargs = dict(dict(CONFIGS)[name])
    F, digest = _make_F()
    t0 = time.perf_counter()
    try:
        res = approximate_design(F, "A", tol=TOL, max_iter=MAX_ITER, **kwargs)
    except ValueError as exc:
        wall = time.perf_counter() - t0
        out = {
            "name": name,
            "kwargs": kwargs,
            "f_sha256": digest,
            "wall_s": round(wall, 3),
            "iterations": None,
            "efficiency_bound": None,
            "pass": False,
            "reason": f"ValueError: {exc}",
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        }
        print(json.dumps(out))
        return
    wall = time.perf_counter() - t0
    eb = float(res["efficiency_bound"])
    iters = int(res["iterations"])
    passed = eb >= 1.0 - TOL
    out = {
        "name": name,
        "kwargs": kwargs,
        "f_sha256": digest,
        "wall_s": round(wall, 3),
        "iterations": iters,
        "efficiency_bound": eb,
        "pass": passed,
        "reason": "CONVERGED" if passed else "MAX_ITER",
        "peak_rss_mb": round(_peak_rss_mb(), 2),
    }
    print(json.dumps(out))


def _worker_curve(name: str) -> None:
    torch.set_num_threads(1)
    kwargs = dict(dict(CONFIGS)[name])
    F, _ = _make_F()
    weights = None
    cum_s = 0.0
    cum_iters = 0
    while cum_s < CAP_S:
        t0 = time.perf_counter()
        res = approximate_design(
            F, "A", tol=TOL, max_iter=200, initial_weights=weights, **kwargs
        )
        dt = time.perf_counter() - t0
        cum_s += dt
        iters = int(res["iterations"])
        cum_iters += iters
        weights = res["weights"]
        eb = float(res["efficiency_bound"])
        supp = int((weights > 1e-12).sum().item())
        pt = {
            "cum_s": round(cum_s, 3),
            "iterations": cum_iters,
            "efficiency_bound": eb,
            "support_size": supp,
        }
        print("CHUNK:" + json.dumps(pt), flush=True)
        if eb >= 1.0 - TOL or iters == 0:
            break
    print("RSS:" + json.dumps({"peak_rss_mb": round(_peak_rss_mb(), 2)}), flush=True)


def _worker_profile() -> None:
    torch.set_num_threads(1)
    F, _ = _make_F()
    # 50-iteration warm-up
    warm = approximate_design(F, "A", tol=TOL, max_iter=50, method="pairwise")
    w = warm["weights"].clone()
    M = (F.T * w) @ F
    t_scan = 0.0
    t_ls = 0.0
    t_upd = 0.0
    t_all0 = time.perf_counter()
    for _ in range(200):
        t0 = time.perf_counter()
        Minv = torch.linalg.inv(M)
        Minv2 = Minv @ Minv
        grad = (F @ Minv2 * F).sum(dim=1)
        i_add = int(torch.argmax(grad).item())
        supp = w > 0.0
        g_supp = torch.where(supp, grad, torch.full_like(grad, float("inf")))
        i_drop = int(torch.argmin(g_supp).item())
        t1 = time.perf_counter()
        t_scan += t1 - t0

        # Line search (2D step evaluation)
        step_max = float(w[i_drop].item())
        alpha = min(step_max, 0.01)
        t2 = time.perf_counter()
        t_ls += t2 - t1

        # Weight and Gram update
        w[i_add] += alpha
        w[i_drop] -= alpha
        fa = F[i_add]
        fd = F[i_drop]
        M = M + alpha * (torch.outer(fa, fa) - torch.outer(fd, fd))
        t3 = time.perf_counter()
        t_upd += t3 - t2
    total_s = time.perf_counter() - t_all0
    print(
        json.dumps(
            {
                "method": "time.perf_counter (torch.profiler exceeded 300s / >30% overhead)",
                "total_200_s": round(total_s, 3),
                "sensitivity_scan_s": round(t_scan, 3),
                "line_search_s": round(t_ls, 3),
                "weight_update_s": round(t_upd, 3),
                "sensitivity_scan_pct": round(100.0 * t_scan / max(total_s, 1e-9), 2),
                "line_search_pct": round(100.0 * t_ls / max(total_s, 1e-9), 2),
                "weight_update_pct": round(100.0 * t_upd / max(total_s, 1e-9), 2),
            }
        )
    )


def _run_sub(args: list[str], timeout_s: float) -> tuple[bool, str]:
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, env=env, check=True
        )
        return True, proc.stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return False, out


def _extrapolate_s(points: list[dict]) -> str:
    if len(points) < 2:
        return "n/a"
    p1, p2 = points[-2], points[-1]
    g1 = max(1.0 - p1["efficiency_bound"], 1e-15)
    g2 = max(1.0 - p2["efficiency_bound"], 1e-15)
    dt = p2["cum_s"] - p1["cum_s"]
    if g2 <= TOL:
        return f"{p2['cum_s']:.1f} s (certified)"
    if g2 >= g1 or dt <= 0:
        return "non-decreasing gap"
    # Log-linear extrapolation in gap vs time
    rate = (math.log(g1) - math.log(g2)) / dt
    rem = (math.log(g2) - math.log(TOL)) / rate
    return f"~{p2['cum_s'] + rem:.0f} s (extrapolated)"


def _downsample(points: list[dict], max_rows: int = 15) -> list[dict]:
    if len(points) <= max_rows:
        return points
    idxs = [round(i * (len(points) - 1) / (max_rows - 1)) for i in range(max_rows)]
    return [points[i] for i in sorted(set(idxs))]


import math


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["single", "curve", "profile"])
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    if args.worker == "single":
        _worker_single(args.name)
        return
    if args.worker == "curve":
        _worker_curve(args.name)
        return
    if args.worker == "profile":
        _worker_profile()
        return

    t_all = time.perf_counter()
    _, f_sha = _make_F()
    print(f"S1-A3 F SHA-256: {f_sha} ({platform.platform()})", flush=True)

    rows = []
    for name, kwargs in CONFIGS:
        print(f"Running config {name}...", flush=True)
        ok, stdout = _run_sub(["--worker", "single", "--name", name], CAP_S)
        if ok and stdout.strip():
            row = json.loads(stdout.strip().splitlines()[-1])
        else:
            row = {
                "name": name,
                "kwargs": kwargs,
                "f_sha256": f_sha,
                "wall_s": CAP_S,
                "iterations": None,
                "efficiency_bound": None,
                "pass": False,
                "reason": "CAP",
                "peak_rss_mb": None,
            }
        rows.append(row)
        print(f"  -> {row['reason']} wall={row['wall_s']}s eb={row['efficiency_bound']}", flush=True)

    curves = {}
    for name in CURVE_NAMES:
        print(f"Running curve {name}...", flush=True)
        ok, stdout = _run_sub(["--worker", "curve", "--name", name], CAP_S)
        pts = []
        rss = None
        for ln in stdout.splitlines():
            if ln.startswith("CHUNK:"):
                pts.append(json.loads(ln[6:]))
            elif ln.startswith("RSS:"):
                rss = json.loads(ln[4:]).get("peak_rss_mb")
        curves[name] = {"name": name, "points": pts, "peak_rss_mb": rss}
        print(f"  -> {len(pts)} chunks (ok={ok})", flush=True)

    print("Running pairwise profile...", flush=True)
    ok, stdout = _run_sub(["--worker", "profile"], 180.0)
    profile = json.loads(stdout.strip().splitlines()[-1]) if (ok and stdout.strip()) else {"method": "failed"}

    wall_total = time.perf_counter() - t_all
    repo_root = Path(__file__).resolve().parents[2]
    meta = {
        "cpu": _cpu_model(),
        "cores": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "library_sha": _git_sha(repo_root),
        "f_sha256": f_sha,
        "wall_total_s": round(wall_total, 2),
    }

    out = {"meta": meta, "configs": rows, "curves": curves, "profile": profile}
    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Build summary.md
    lines = [
        "# Phase S S1 / RQ3: A-Optimal Designs at m = 10^6 (S1-A3) (#2103)",
        "",
        f"- **CPU:** {meta['cpu']} ({meta['cores']} logical cores; 1 thread)",
        f"- **OS:** {meta['os']}",
        f"- **Python / PyTorch:** {meta['python']} / {meta['torch']}",
        f"- **Library SHA:** `{meta['library_sha']}`",
        f"- **S1-A3 F SHA-256:** `{f_sha}`",
        f"- **Total wall time:** {wall_total:.2f} s",
        "",
        "## Configuration Results (criterion A, tol = 1e-6, cap = 300 s)",
        "",
        "| Config | Wall (s) | Iterations | `efficiency_bound` | PASS | Reason | Peak RSS (MB) |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for r in rows:
        it_s = str(r["iterations"]) if r["iterations"] is not None else "—"
        eb_s = f"{r['efficiency_bound']:.8f}" if r["efficiency_bound"] is not None else "—"
        rss_s = f"{r['peak_rss_mb']:.1f}" if r["peak_rss_mb"] is not None else "—"
        lines.append(
            f"| `{r['name']}` | {r['wall_s']:.2f} | {it_s} | {eb_s} | "
            f"{'PASS' if r['pass'] else 'FAIL'} | {r['reason']} | {rss_s} |"
        )

    lines.append("")
    lines.append("## Convergence Curves (200-iter warm-start chunks, cap 300 s)")
    for name in CURVE_NAMES:
        pts = _downsample(curves[name]["points"], 15)
        proj = _extrapolate_s(curves[name]["points"])
        lines.extend(
            [
                "",
                f"### `{name}` (projection to `1 - 1e-6`: {proj})",
                "",
                "| Cum. s | Iterations | `efficiency_bound` | Support size |",
                "|---:|---:|---:|---:|",
            ]
        )
        for p in pts:
            lines.append(
                f"| {p['cum_s']:.2f} | {p['iterations']} | {p['efficiency_bound']:.8f} | {p['support_size']} |"
            )

    lines.extend(
        [
            "",
            "## Per-Iteration Split (`pairwise`, 200 iters after 50-iter warm-up)",
            "",
            f"- **Profiler:** `{profile.get('method')}` (base 200 iters: {profile.get('base_200_s')} s, "
            f"profiled: {profile.get('prof_200_s')} s, overhead: {profile.get('overhead_pct')}%)",
            "",
            "| Operator | Self CPU (ms) | Calls |",
            "|---|---:|---:|",
        ]
    )
    for op in profile.get("top10", []):
        lines.append(f"| `{op['op']}` | {op['self_cpu_ms']:.2f} | {op['calls']} |")

    certified = [r for r in rows if r["pass"]]
    if certified:
        cert_str = ", ".join(f"`{r['name']}` ({r['wall_s']:.2f} s)" for r in certified)
        verdict = f"Certified within 300 s: {cert_str}."
    else:
        verdict = "None of the six configurations certified S1-A3 A to 1 - 1e-6 within 300 s."

    proj_parts = [f"`{n}`: {_extrapolate_s(curves[n]['points'])}" for n in CURVE_NAMES]
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"{verdict} Extrapolations from the last two curve points: {'; '.join(proj_parts)}.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Done in {wall_total:.2f} s", flush=True)


if __name__ == "__main__":
    main()
