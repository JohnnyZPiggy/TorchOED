"""Compare full interior vs active-set maximin on stalled logistic cells (#1992)."""
import json, math, os, pathlib, platform, subprocess, sys, time

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
CELLS = [(2, 100, 1), (2, 1000, 0), (2, 1000, 1), (2, 1000, 2), (8, 1000, 0), (8, 1000, 1), (8, 1000, 2)]
CMD = r".venv\Scripts\python.exe reports/p3-maximin-active-set-stalls/run.py"

if "--cell" in sys.argv:
    import torch
    from torchoed import maximin_certificate, maximin_design
    from torchoed.solvers.interior_point import _maximin_active_set
    from torchoed.solvers.maximin import _maximin_interior, _maximin_locals

    torch.set_num_threads(1)
    K, m, seed = map(int, sys.argv[2:5])
    mode = sys.argv[5]
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(K, generator=gen, dtype=torch.float64)
    b = 0.5 + torch.rand(K, generator=gen, dtype=torch.float64)
    x = torch.linspace(-3, 3, m, dtype=torch.float64)
    s = torch.sigmoid(a[:, None] + b[:, None] * x)
    F = (s * (1 - s)).sqrt()[:, :, None] * torch.stack((torch.ones_like(x), x), -1)
    meta = [None, None]
    t0 = time.perf_counter()
    if mode == "interior":
        res = maximin_design(F, "D", method="interior")
    else:
        meta = [0, 0]
        local, bounds, supp = _maximin_locals(F, "D", None, 1e-9, 100_000, return_support=True)
        def _solve(Fs, sub_tol):
            meta[0] += 1
            meta[1] = int(Fs.shape[1])
            return _maximin_interior(Fs, "D", None, local, bounds, sub_tol, 10_000)
        res = _maximin_active_set(F, "D", None, local, bounds, supp, _solve, 1e-6)
    wall = time.perf_counter() - t0
    cert = maximin_certificate(F, res["weights"], "D", lam=res["lam"])
    ok = (math.isclose(float(res["ratio_bound"]), float(cert["ratio_bound"]), rel_tol=1e-12, abs_tol=0.0)
          and math.isclose(float(res["worst_efficiency_lower"]), float(cert["worst_efficiency_lower"]), rel_tol=1e-12, abs_tol=0.0))
    print(json.dumps(dict(
        status="DONE", reason=res["reason"], ratio_bound=float(res["ratio_bound"]),
        worst_efficiency_lower=float(res["worst_efficiency_lower"]), iterations=int(res["iterations"]),
        rounds=meta[0], final_S=meta[1], seconds=wall, cert_check="PASS" if ok else "FAIL",
        torch=torch.__version__,
    ), allow_nan=False))
    sys.exit(0)

root = pathlib.Path(__file__).resolve().parent
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
rows = []
for K, m, seed in CELLS:
    for mode in ("interior", "active_set"):
        row = dict(K=K, m=m, seed=seed, mode=mode)
        try:
            p = subprocess.run([sys.executable, __file__, "--cell", str(K), str(m), str(seed), mode],
                               capture_output=True, text=True, timeout=300)
            row.update(json.loads(p.stdout) if p.returncode == 0 else dict(status="ERROR", reason=p.stderr.strip()[-200:]))
        except subprocess.TimeoutExpired:
            row.update(status="TIMEOUT", reason="timeout_300s", seconds=300.0)
        rows.append(row)
        print(K, m, seed, mode, row.get("reason"), row.get("ratio_bound"), row.get("seconds"), flush=True)

out = dict(library_sha=sha, cpu="AMD Ryzen 7 4800H", processor=platform.processor(),
           python=platform.python_version(), torch=next(r["torch"] for r in rows if "torch" in r),
           threads=1, command=CMD, rows=rows)
(root / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
by = {(r["K"], r["m"], r["seed"], r["mode"]): r for r in rows}
a_ok = sum(by[(K, m, s, "active_set")].get("reason") == "certified" and by[(K, m, s, "active_set")].get("ratio_bound", 0) >= 1 - 1e-6 for K, m, s in CELLS)
b_ok = sum(by[(K, m, s, "interior")].get("reason") == "certified" and by[(K, m, s, "interior")].get("ratio_bound", 0) >= 1 - 1e-6 for K, m, s in CELLS)
lines = [
    "# Active-set vs full interior on stalled logistic maximin cells (#1992)",
    f"Library `{sha[:12]}`; CPU {out['cpu']}, Python {out['python']}, torch {out['torch']}, 1 thread; command `{CMD}`.",
    f"active set certified {a_ok}/7, full interior {b_ok}/7",
    "",
    "| K | m | seed | Full reason / ratio / iter / s | Active reason / ratio / iter / rounds / |S| / s | Cert |",
    "|---:|---:|---:|---|---|---|",
]
for K, m, s in CELLS:
    fi, ac = by[(K, m, s, "interior")], by[(K, m, s, "active_set")]
    ft = f"{fi.get('reason')} / {fi.get('ratio_bound', 0):.8f} / {fi.get('iterations')} / {fi.get('seconds', 0):.2f}s" if fi.get("status") == "DONE" else fi.get("status")
    at = f"{ac.get('reason')} / {ac.get('ratio_bound', 0):.8f} / {ac.get('iterations')} / {ac.get('rounds')} / {ac.get('final_S')} / {ac.get('seconds', 0):.2f}s" if ac.get("status") == "DONE" else ac.get("status")
    lines.append(f"| {K} | {m} | {s} | {ft} | {at} | {fi.get('cert_check', 'NA')}/{ac.get('cert_check', 'NA')} |")
(root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
