"""P3/P9/P4 defaults: maximin applications (#944) and logistic scaling (#978) with method='interior'."""
from __future__ import annotations
import json, math, os, platform, subprocess, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
ROOT, OUT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent


def _build_app(name: str):
    import torch
    if name == "mm":
        x = torch.arange(101, dtype=torch.float64) / 100
        return torch.stack([torch.stack((x / (k + x), -x / (k + x).square()), -1) for k in [0.25, 0.5, 1.0, 2.0, 4.0]])
    x = torch.arange(101, dtype=torch.float64) / 10
    return torch.stack([torch.stack((torch.ones_like(x), x / (k + x), -x / (k + x).square()), -1) for k in [0.5, 1.0, 2.0, 4.0, 8.0]])


def _build_logistic(K: int, m: int, seed: int):
    import torch
    gen = torch.Generator().manual_seed(seed)
    a, b = torch.randn(K, generator=gen, dtype=torch.float64), 0.5 + torch.rand(K, generator=gen, dtype=torch.float64)
    x = torch.linspace(-3, 3, m, dtype=torch.float64)
    s = torch.sigmoid(a[:, None] + b[:, None] * x)
    return (s * (1 - s)).sqrt()[:, :, None] * torch.stack((torch.ones_like(x), x), -1)


def _eval_one(F, crit: str) -> dict:
    import torch
    from torchoed import maximin_certificate, maximin_design
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res = maximin_design(F, crit, method="interior")
    wall = time.perf_counter() - t0
    w = res["weights"]
    cert = maximin_certificate(F, w, crit, lam=res["lam"])
    rb, crb = float(res["ratio_bound"]), float(cert["ratio_bound"])
    chk = "PASS" if math.isclose(rb, crb, rel_tol=1e-12, abs_tol=0.0) else "FAIL"
    return dict(status="DONE", ratio_bound=rb, worst_efficiency_lower=float(res["worst_efficiency_lower"]),
                reason=str(res["reason"]), iterations=int(res["iterations"]), wall_time_s=wall,
                weight_sum=float(w.sum().item()), weight_min=float(w.min().item()),
                cert_ratio_bound=crb, cert_check=chk, certified=rb >= 1.0 - 1e-6)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--cell":
        K, m, seed = map(int, sys.argv[2:5])
        print(json.dumps(_eval_one(_build_logistic(K, m, seed), "D"), allow_nan=False))
        return
    import torch
    torch.set_num_threads(1)
    start, budget = time.monotonic(), 1800.0
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    old_apps = {(r["instance"], r["criterion"]): r for r in json.loads((ROOT / "reports/w23-maximin-design-apps/results.json").read_text(encoding="utf-8"))["rows"]}
    old_scale = {(r["K"], r["m"], r["seed"]): r for r in json.loads((ROOT / "reports/w23-maximin-scale-postfix/results.json").read_text(encoding="utf-8"))["rows"]}

    app_rows = [dict(_eval_one(_build_app(n), c), instance=n, criterion=c) for n in ("mm", "emax") for c in ("D", "A")]
    scale_rows, expired = [], False
    for K in (2, 8, 32):
        for m in (100, 1000):
            for seed in range(3):
                row = dict(K=K, m=m, criterion="D", seed=seed, status="NOT_RUN")
                rem = budget - (time.monotonic() - start)
                if expired or rem <= 0:
                    row["reason"], expired = "1800s cap", True
                else:
                    try:
                        p = subprocess.run([sys.executable, __file__, "--cell", str(K), str(m), str(seed)], capture_output=True, text=True, timeout=rem)
                        row.update(json.loads(p.stdout)) if p.returncode == 0 else row.update(status="ERROR", reason=p.stderr.strip()[-300:])
                    except subprocess.TimeoutExpired:
                        row.update(status="NOT_RUN", reason="1800s cap"); expired = True
                scale_rows.append(row)

    total_wall = time.monotonic() - start
    out = dict(library_sha=sha, cpu=f"AMD Ryzen 7 4800H ({platform.processor()})", python=platform.python_version(),
               torch=torch.__version__, threads=1, command=r".venv\Scripts\python.exe reports/p3-maximin-interior-apps/run.py",
               total_wall_s=total_wall, applications=app_rows, logistic_scaling=scale_rows)
    (OUT / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    fmt = lambda r: f"— | {r.get('reason', r.get('status', 'NOT_RUN'))} | —" if r.get("status", "DONE") != "DONE" else f"{r['ratio_bound']:.6f} | {r['reason']} | {r['wall_time_s']:.2f}"
    oa = sum(old_apps[(r["instance"], r["criterion"])]["ratio_bound"] >= 1.0 - 1e-6 for r in app_rows)
    na = sum(bool(r.get("certified")) for r in app_rows)
    os_c = sum(old_scale[(r["K"], r["m"], r["seed"])].get("ratio_bound", 0.0) >= 1.0 - 1e-6 for r in scale_rows if old_scale[(r["K"], r["m"], r["seed"])].get("status") == "DONE")
    ns_c = sum(bool(r.get("certified")) for r in scale_rows)

    lines = [
        "# P3/P9 Maximin Applications & Logistic Scaling with `method=\"interior\"` (#1974)",
        f"CPU: {out['cpu']} · Python {out['python']} · PyTorch {out['torch']} · threads 1 · SHA `{sha[:8]}` · wall `{total_wall:.2f} s`",
        f"Command: `{out['command']}` · fresh `maximin_certificate` PASS: apps `{sum(r['cert_check']=='PASS' for r in app_rows)}/4`, scaling `{sum(r.get('cert_check')=='PASS' for r in scale_rows)}/{sum(r['status']=='DONE' for r in scale_rows)}`",
        "",
        "| Case | Crit | Old ratio | Old reason | Old s | New ratio | New reason | New s | Iters |",
        "|---|---|---:|---|---:|---:|---|---:|---:|",
        *[f"| {r['instance']} | {r['criterion']} | {fmt(old_apps[(r['instance'], r['criterion'])])} | {fmt(r)} | {r['iterations']} |" for r in app_rows],
        f"certified: old {oa}/4, new {na}/4",
        "",
        "| K | m | Seed | Old ratio | Old reason | Old s | New ratio | New reason | New s | Iters |",
        "|---:|---:|---:|---:|---|---:|---:|---|---:|---:|",
        *[f"| {r['K']} | {r['m']} | {r['seed']} | {fmt(old_scale[(r['K'], r['m'], r['seed'])])} | {fmt(r)} | {r['iterations'] if r['status']=='DONE' else '—'} |" for r in scale_rows],
        f"certified: old {os_c}/18, new {ns_c}/18",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
