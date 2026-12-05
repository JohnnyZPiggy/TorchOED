import csv, json, math, platform, runpy, subprocess, sys
from pathlib import Path
import torch
from torchoed import a_optimality, d_optimality, i_optimality, polynomial_features, weighted_information

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
torch.set_num_threads(1)
moments = runpy.run_path(str(ROOT / "benchmarks/oedbench/run.py"))["moments"]

def grid_and_features(k):
    axis = torch.linspace(-1, 1, 5, dtype=torch.float64)
    grid = axis[:, None] if k == 1 else torch.cartesian_prod(*[axis] * k)
    return grid, polynomial_features(grid, 2)

def save_json(name, obj):
    (DIR / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

if "--freeze" in sys.argv:
    with (DIR / "Fx.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["k", "features"])
        for k in range(1, 6):
            for row in grid_and_features(k)[1].tolist():
                w.writerow([k, json.dumps(row)])
    save_json("B.json", {str(k): moments(k).tolist() for k in range(1, 6)})
    sys.exit(0)

ref = json.loads((DIR / "r.json").read_text(encoding="utf-8"))
rt = json.loads((DIR / "runtime.json").read_text(encoding="utf-8"))
probs = json.loads((ROOT / "benchmarks/oedbench/problems.json").read_text(encoding="utf-8"))["problems"]
seed = {r["id"]: r for r in json.loads((ROOT / "reports/i1-oedbench-seed/results.json").read_text(encoding="utf-8"))["results"]}
cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
    capture_output=True, text=True, check=True).stdout.strip() if sys.platform == "win32" else platform.processor()

rows, cache = [], {}
for prob in probs:
    pid, k, crit = prob["id"], prob["k"], prob["criterion"]
    if k not in cache:
        cache[k] = grid_and_features(k)
    grid, F = cache[k]
    w_r = torch.tensor(ref[pid]["weights"], dtype=torch.float64)
    M = weighted_information(F, w_r)
    inv, p = torch.linalg.inv(M), F.shape[1]
    B = moments(k) if crit == "I" else torch.eye(p, dtype=torch.float64)
    v_r = float(d_optimality(M) if crit == "D" else -a_optimality(M) if crit == "A" else -i_optimality(M, B))
    v_seed = seed[pid]["value"]
    eff = math.exp((v_r - v_seed) / p) if crit == "D" else v_seed / v_r
    g = (F @ inv * F).sum(1) if crit == "D" else (F @ (inv @ B @ inv) * F).sum(1)
    bound = float((p if crit == "D" else torch.trace(B @ inv)) / g.max())
    r_val = float(ref[pid]["scalars"]["Phi.best"])
    r_scale = math.exp(v_r / p) if crit == "D" else p / (-v_r)
    r_err = abs(r_scale - r_val) / abs(r_val)
    verdict = "MATCH" if abs(eff - 1.0) <= 1e-8 and r_err <= 1e-10 else "NO MATCH"
    t_act = float(ref[pid]["scalars"]["t.act"])
    support = [{"index_1based": i + 1, "point": [round(c, 6) for c in grid[i].tolist()], "weight": float(v)}
               for i, v in enumerate(w_r) if v > 1e-8]
    rows.append(dict(id=pid, k=k, criterion=crit, call=ref[pid]["call"], r_value=r_val,
                     torchoed_value=v_r, seed_value=v_seed, efficiency_vs_seed=eff,
                     certified_bound=bound, r_scale_error=r_err, t_act=t_act, verdict=verdict, support=support))

n_match = sum(r["verdict"] == "MATCH" for r in rows)
total_r = sum(r["t_act"] for r in rows)
save_json("results.json", dict(run_id=rt["run_id"], source_sha=rt["source_sha"], R_version=rt["R_version"],
    OptimalDesign=rt["packages"]["OptimalDesign"], python=platform.python_version(), torch=torch.__version__,
    cpu=cpu, match_count=n_match, no_match_count=len(rows) - n_match, total_r_seconds=total_r, problems=rows))

lines = [
    "# OEDBench Seed R Runner (`OptimalDesign` 1.0.1 `od_REX`)", "",
    f"R run `{rt['run_id']}` (source `{rt['source_sha']}`); {rt['R_version']}; OptimalDesign {rt['packages']['OptimalDesign']}; "
    f"Python {platform.python_version()}; torch {torch.__version__}; CPU: {cpu}.",
    f"Verdicts: **{n_match}/{len(rows)} MATCH**; total R seconds (`t.act`): {total_r:.4f}s.", "",
    "| id | R value | TorchOED value | efficiency_vs_seed | certified_bound | R_scale_error | R seconds (`t.act`) | verdict |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    *[f"| {r['id']} | {r['r_value']:.12g} | {r['torchoed_value']:.12g} | {r['efficiency_vs_seed']:.12g} | "
      f"{r['certified_bound']:.12g} | {r['r_scale_error']:.3e} | {r['t_act']:.4f} | {r['verdict']} |" for r in rows],
]
(DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(f"{n_match}/{len(rows)} MATCH; total_r_seconds={total_r:.4f}s")
