import json, platform, time
from pathlib import Path
import torch
from torchoed import approximate_design, maximin_design

torch.set_num_threads(1)
ROOT, OUT = Path(__file__).resolve().parents[2], Path(__file__).resolve().parent
x_mm = torch.arange(101, dtype=torch.float64) / 100
F_mm = torch.stack([torch.stack((x_mm / (k + x_mm), -x_mm / (k + x_mm).square()), -1) for k in [0.25, 0.5, 1.0, 2.0, 4.0]])
x_em = torch.arange(101, dtype=torch.float64) / 10
F_em = torch.stack([torch.stack((torch.ones_like(x_em), x_em / (k + x_em), -x_em / (k + x_em).square()), -1) for k in [0.5, 1.0, 2.0, 4.0, 8.0]])

rows = []
for name, x, F, g1_rel in [("mm", x_mm, F_mm, "reports/w23-maximin-mm/results.json"), ("emax", x_em, F_em, "reports/w23-maximin-emax/results.json")]:
    g1_rows = json.loads((ROOT / g1_rel).read_text(encoding="utf-8"))["rows"]
    p = F.shape[-1]
    local_dets = [torch.linalg.det(F[j].T @ (F[j] * approximate_design(F[j], "D")["weights"][:, None])) for j in range(F.shape[0])]
    for crit in ("D", "A"):
        t0 = time.perf_counter()
        res = maximin_design(F, crit)
        wall = time.perf_counter() - t0
        w = res["weights"]
        support = [{"index": int(i), "x": float(x[i]), "weight": float(w[i])} for i in torch.nonzero(w > 1e-6, as_tuple=False).flatten().tolist()]
        d_effs = [float((torch.linalg.det(F[j].T @ (F[j] * w[:, None])) / local_dets[j]) ** (1.0 / p)) for j in range(F.shape[0])]
        best_g1 = max((r for r in g1_rows if r["criterion"] == crit and r["design"].startswith("local_")), key=lambda r: r["worst_efficiency_lower"])
        row = dict(instance=name, criterion=crit, weights=support, worst_efficiency_lower=float(res["worst_efficiency_lower"]),
                   ratio_bound=float(res["ratio_bound"]), reason=res["reason"], iterations=int(res["iterations"]),
                   temperature=float(res["temperature"]), wall_time_s=wall, best_g1_local_design=best_g1["design"],
                   best_g1_local_worst_efficiency_lower=float(best_g1["worst_efficiency_lower"]),
                   dense_d_efficiencies=d_effs, dense_d_min=min(d_effs))
        if crit == "D":
            row["dense_d_check"] = "PASS" if min(d_effs) >= row["worst_efficiency_lower"] - 1e-9 else "FAIL"
        rows.append(row)

out = dict(source_sha="8119c68b9a53ab47c70895d801f9f4840d2969e1", cpu="AMD Ryzen 7 4800H", processor=platform.processor(),
           python=platform.python_version(), torch=torch.__version__, threads=1, rows=rows)
(OUT / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

lines = [
    "# W23 maximin_design on MM and Emax applications (#944)",
    f"Source `{out['source_sha']}`; CPU {out['cpu']} ({out['processor']}), Python {out['python']}, torch {out['torch']}, `torch.set_num_threads(1)`.",
    "Inputs identical to #908 (MM, F 5x101x2) and #909 (Emax, F 5x101x3); defaults (`maximin_design(F, c)` with §164 away-step), no tuning.",
    "| Instance | Crit | Support | Worst eff. lower | Ratio bound | Reason | Iters | Temp | Wall (s) | Best G1 local | Dense D check |",
    "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
]
for r in rows:
    chk = f"{r['dense_d_check']} (min={r['dense_d_min']:.6f})" if "dense_d_check" in r else f"info (min_D={r['dense_d_min']:.6f})"
    lines.append(f"| {r['instance']} | {r['criterion']} | {len(r['weights'])} | {r['worst_efficiency_lower']:.6f} | {r['ratio_bound']:.6f} | {r['reason']} | {r['iterations']} | {r['temperature']:.6g} | {r['wall_time_s']:.3f} | {r['best_g1_local_worst_efficiency_lower']:.6f} ({r['best_g1_local_design']}) | {chk} |")
lines.append("Wall times are informational only (single-threaded local CPU). Regenerate via `python reports/w23-maximin-design-apps/run.py`.")
(OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
