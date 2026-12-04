"""Frozen #888-postfix (#978) CPU maximin_design scaling rerun (K<=32, m<=1000, D, seeds 0-2); 1800s cap."""
import datetime, json, math, os, pathlib, platform, statistics, subprocess, sys, time
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
if "--cell" in sys.argv:
    import torch
    from torchoed import maximin_certificate, maximin_design
    torch.set_num_threads(1)
    K, m, seed = map(int, sys.argv[2:5])
    c = sys.argv[5]
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(K, generator=gen, dtype=torch.float64)
    b = 0.5 + torch.rand(K, generator=gen, dtype=torch.float64)
    x = torch.linspace(-3, 3, m, dtype=torch.float64)
    s = torch.sigmoid(a[:, None] + b[:, None] * x)
    F = (s * (1 - s)).sqrt()[:, :, None] * torch.stack((torch.ones_like(x), x), -1)
    t0 = time.perf_counter()
    res = maximin_design(F, c)
    wall = time.perf_counter() - t0
    cert = maximin_certificate(F, res["weights"], c, lam=res["lam"])
    chk = "PASS" if (math.isclose(float(res["ratio_bound"]), float(cert["ratio_bound"]), rel_tol=1e-12, abs_tol=0.0) and math.isclose(float(res["worst_efficiency_lower"]), float(cert["worst_efficiency_lower"]), rel_tol=1e-12, abs_tol=0.0)) else "FAIL"
    w_err = abs(float(res["weights"].sum().item()) - 1.0)
    print(json.dumps(dict(status="DONE", wall_time_s=wall, ratio_bound=float(res["ratio_bound"]), worst_efficiency_lower=float(res["worst_efficiency_lower"]), reason=res["reason"], iterations=int(res["iterations"]), temperature=float(res["temperature"]), cert_ratio_bound=float(cert["ratio_bound"]), cert_worst_efficiency_lower=float(cert["worst_efficiency_lower"]), cert_ratio_check=chk, weight_sum_error=w_err, python=platform.python_version(), torch=torch.__version__, cpu="AMD Ryzen 7 4800H", processor=platform.processor(), threads=torch.get_num_threads()), allow_nan=False))
    sys.exit(0)
p, start, budget, rows, expired = pathlib.Path(__file__).resolve().parent, time.monotonic(), 1800.0, [], False
out = dict(source_sha="5650cd11d47572f9365c1e465be33a24c2a0e9d7", cpu="AMD Ryzen 7 4800H", processor=platform.processor(), python=platform.python_version(), threads=1, budget_seconds=budget, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), isolation="Single-threaded local CPU run alone; no concurrent timing jobs.", rows=rows)
for K in [2, 8, 32]:
    for m in [100, 1000]:
        for c in ["D"]:
            for seed in range(3):
                row = dict(K=K, m=m, criterion=c, seed=seed, status="NOT_RUN")
                rem = budget - (time.monotonic() - start)
                if expired or rem <= 0:
                    row["reason"], expired = "1800s total CPU budget exhausted", True
                else:
                    try:
                        run = subprocess.run([sys.executable, __file__, "--cell", str(K), str(m), str(seed), c], capture_output=True, text=True, timeout=rem)
                        row.update(json.loads(run.stdout)) if run.returncode == 0 else row.update(status="ERROR", reason=run.stderr.strip())
                    except subprocess.TimeoutExpired:
                        row.update(status="TIMEOUT", reason="1800s total CPU budget exhausted")
                        expired = True
                rows.append(row)
                out["wall_seconds"] = time.monotonic() - start
                (p / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
                print({k: row.get(k) for k in ["K", "m", "criterion", "seed", "status", "reason", "iterations", "wall_time_s", "cert_ratio_check", "weight_sum_error"]}, flush=True)
out["torch"] = next((r["torch"] for r in rows if "torch" in r), "unknown")
out["medians"] = [dict(K=K, m=m, criterion=c, n=len(vs), median_wall_s=statistics.median(vs), median_ratio_bound=statistics.median(r["ratio_bound"] for r in rs), median_worst_efficiency_lower=statistics.median(r["worst_efficiency_lower"] for r in rs)) for K in [2, 8, 32] for m in [100, 1000] for c in ["D"] if (rs := [r for r in rows if (r["K"], r["m"], r["criterion"], r["status"]) == (K, m, c, "DONE")]) and (vs := [r["wall_time_s"] for r in rs])]
done = [r for r in rows if r["status"] == "DONE"]
out["status"] = "COMPLETE" if len(done) == len(rows) else "PARTIAL"
out["max_weight_sum_error"] = max((r["weight_sum_error"] for r in done), default=None)
(p / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
c2 = next((r for r in rows if (r["K"], r["m"], r["criterion"], r["seed"]) == (2, 1000, "D", 2)), {})
c2_txt = f"{c2.get('status')} (reason={c2.get('reason')}, wall={c2.get('wall_time_s', 0):.2f}s, ratio={c2.get('ratio_bound', 0):.6f}, cert={c2.get('cert_ratio_check')}, w_err={c2.get('weight_sum_error', 0):.2e})" if c2.get("status") == "DONE" else f"{c2.get('status')} ({c2.get('reason')})"
lines = ["# CPU maximin_design scaling rerun (#888-postfix, #978)", f"Status: {out['status']} ({len(done)}/{len(rows)} calls); total wall {out['wall_seconds']:.2f}s (budget {int(budget)}s); start {out['started_utc']}.", f"Source `{out['source_sha']}`; CPU {out['cpu']} ({out['processor']}), Python {out['python']}, torch {out['torch']}, `torch.set_num_threads(1)`, run alone.", f"Frozen logistic features (#838), K in {{2,8,32}}, m in {{100,1000}}, D, seeds 0-2. Fresh cert (with `lam`) rtol 1e-12: {sum(r['cert_ratio_check']=='PASS' for r in done)}/{len(done)} PASS; max `weight_sum_error`: {out['max_weight_sum_error']:.2e}." if done else f"Frozen logistic features (#838), K in {{2,8,32}}, m in {{100,1000}}, D, seeds 0-2. Fresh cert: 0/0 PASS.", "| K | m | Crit | n | Med. wall (s) | Med. ratio | Med. worst eff. |", "|---:|---:|---|---:|---:|---:|---:|"] + [f"| {x['K']} | {x['m']} | {x['criterion']} | {x['n']} | {x['median_wall_s']:.4f} | {x['median_ratio_bound']:.6f} | {x['median_worst_efficiency_lower']:.6f} |" for x in out["medians"]] + [f"Formerly failing cell (K=2, m=1000, D, seed=2): {c2_txt}.", r"Note: local CPU timings (`AMD Ryzen 7 4800H`) are not comparable to Codex/Colab; command: `.venv\Scripts\python.exe reports/w23-maximin-scale-postfix/bench.py`."]
(p / "summary.md").write_text("\n".join(lines[:15]) + "\n", encoding="utf-8", newline="\n")
