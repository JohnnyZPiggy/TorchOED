"""Compare OptimalDesign 1.0.1 od_REX (t.max=60) outputs against catalogue v1 bounds."""
import json
import math
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import torch
from torchoed import a_optimality, d_optimality, i_optimality

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
torch.set_num_threads(1)

features = runpy.run_path(str(ROOT / "benchmarks/oedbench/catalogue_grid.py"))["features"]


def main() -> None:
    cat = json.loads((ROOT / "reports/i1-catalogue-grid/catalogue.json").read_text(encoding="utf-8"))
    ref = json.loads((DIR / "r.json").read_text(encoding="utf-8"))
    rt = json.loads((DIR / "runtime.json").read_text(encoding="utf-8"))
    prev = {
        r["id"]: float(r["ratio"])
        for r in json.loads((ROOT / "reports/i1-catalogue-grid-r/results.json").read_text(encoding="utf-8"))["rows"]
    }
    cpu = (
        subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
        ).strip()
        if sys.platform == "win32"
        else platform.processor()
    )

    b_cache: dict[tuple[str, int, str], torch.Tensor] = {}
    rows = []
    for entry in cat["entries"]:
        pid = entry["id"]
        if pid not in ref:
            continue
        family, k, model, crit = entry["family"], entry["k"], entry["model"], entry["criterion"]
        m, p = entry["m"], entry["p"]
        r = ref[pid]
        r_m, r_p = int(r["m"]), int(r["p"])
        pts = torch.tensor(r["points"], dtype=torch.float64)
        w = torch.tensor(r["weights"], dtype=torch.float64)
        _, F_R = features(family, k, model, points=pts)
        M = F_R.mT @ (w[:, None] * F_R)
        if crit == "D":
            v_r = float(d_optimality(M))
        elif crit == "A":
            v_r = float(a_optimality(M))
        else:
            key = (family, k, model)
            if key not in b_cache:
                _, F = features(family, k, model)
                B = F.mT @ F / len(F)
                b_cache[key] = 0.5 * (B + B.mT)
            v_r = float(i_optimality(M, b_cache[key]))
        v_t = float(entry["value"])
        bound = float(entry["efficiency_bound"])
        ratio = math.exp((v_t - v_r) / p) if crit == "D" else v_r / v_t
        if ratio < bound - 1e-12:
            verdict = "CERT_VIOLATED"
        elif r_m == m and r_p == p and abs(ratio - 1.0) <= 1e-6:
            verdict = "MATCH"
        else:
            verdict = "NO MATCH"
        rows.append(
            dict(
                id=pid,
                m=m,
                p=p,
                r_m=r_m,
                r_p=r_p,
                criterion=crit,
                r_value=v_r,
                torchoed_value=v_t,
                efficiency_bound=bound,
                ratio=ratio,
                ratio_tmax6=prev[pid],
                t_act=float(r["t.act"]),
                support_size=len(r["weights"]),
                verdict=verdict,
            )
        )

    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("MATCH", "NO MATCH", "CERT_VIOLATED")}
    total_r = sum(r["t_act"] for r in rows)
    out = dict(
        run_id=rt["run_id"],
        source_sha=rt["source_sha"],
        R_version=rt["R_version"],
        OptimalDesign=rt["packages"]["OptimalDesign"],
        python=platform.python_version(),
        torch=torch.__version__,
        cpu=cpu,
        counts=counts,
        total_r_seconds=total_r,
        rows=rows,
    )
    (DIR / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    lines = [
        "# OEDBench Catalogue v1 R Runner (`OptimalDesign` 1.0.1 `od_REX`, `t.max = 60`)",
        "",
        f"R run `{out['run_id']}` (source `{out['source_sha']}`); {out['R_version']}; "
        f"OptimalDesign {out['OptimalDesign']}; Python {out['python']}; torch {out['torch']}; CPU: {out['cpu']}.",
        f"Verdicts: **MATCH {counts['MATCH']}, NO MATCH {counts['NO MATCH']}, CERT_VIOLATED {counts['CERT_VIOLATED']}** "
        f"({len(rows)} problems); total R seconds (`t.act`): {total_r:.4f}s.",
        "",
        "| id | criterion | r_value | torchoed_value | ratio | ratio_tmax6 | t.act | verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        *[
            f"| {r['id']} | {r['criterion']} | {r['r_value']:.12g} | {r['torchoed_value']:.12g} | "
            f"{r['ratio']:.12g} | {r['ratio_tmax6']:.12g} | {r['t_act']:.12g} | {r['verdict']} |"
            for r in rows
        ],
    ]
    (DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"counts={counts}; total_r_seconds={total_r:.4f}s")


if __name__ == "__main__":
    main()
