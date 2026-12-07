"""Compare AlgDesign 1.2.1.2 optFederov (approximate) against ball-grid catalogue bounds."""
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
    cat = json.loads((ROOT / "reports/i1-catalogue-ball/catalogue.json").read_text(encoding="utf-8"))
    ref = json.loads((DIR / "r.json").read_text(encoding="utf-8"))
    rt = json.loads((DIR / "runtime.json").read_text(encoding="utf-8"))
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
        family, k, model, crit = entry["family"], entry["k"], entry["model"], entry["criterion"]
        m, p = entry["m"], entry["p"]
        v_t, bound = float(entry["value"]), float(entry["efficiency_bound"])
        r = ref[pid]
        r_m, r_p = int(r["m"]), int(r["p"])
        if r.get("status") == "R_ERROR":
            rows.append(
                dict(
                    id=pid, m=m, p=p, r_m=r_m, r_p=r_p, criterion=crit,
                    r_value=None, torchoed_value=v_t, efficiency_bound=bound,
                    ratio=None, elapsed=0.0, support_size=0, verdict="R_ERROR",
                    error=r["error"],
                )
            )
            continue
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
        ratio = math.exp((v_t - v_r) / p) if crit == "D" else v_r / v_t
        reason = None
        if r_m != m or r_p != p:
            verdict = "NO MATCH"
            reason = f"shape mismatch: R ({r_m}, {r_p}) != catalogue ({m}, {p})"
        elif ratio < bound - 1e-9:
            verdict = "CERT_VIOLATED"
        elif abs(ratio - 1.0) <= 1e-6:
            verdict = "MATCH"
        else:
            verdict = "NO MATCH"
        row = dict(
            id=pid, m=m, p=p, r_m=r_m, r_p=r_p, criterion=crit,
            r_value=v_r, torchoed_value=v_t, efficiency_bound=bound,
            ratio=ratio, elapsed=float(r["elapsed"]), support_size=len(r["weights"]),
            verdict=verdict,
        )
        if reason is not None:
            row["reason"] = reason
        rows.append(row)

    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("MATCH", "NO MATCH", "CERT_VIOLATED", "R_ERROR")}
    total_r = sum(r["elapsed"] for r in rows)
    out = dict(
        run_id=rt["run_id"],
        source_sha=rt["source_sha"],
        R_version=rt["R_version"],
        AlgDesign=rt["packages"]["AlgDesign"],
        python=platform.python_version(),
        torch=torch.__version__,
        cpu=cpu,
        counts=counts,
        total_r_seconds=total_r,
        rows=rows,
    )
    (DIR / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    def fmt(x: float | None) -> str:
        return "—" if x is None else f"{x:.12g}"

    lines = [
        f"# OEDBench Ball-Grid Catalogue R Runner (`AlgDesign` {out['AlgDesign']} `optFederov` approximate)",
        "",
        f"R run `{out['run_id']}` (source `{out['source_sha']}`); {out['R_version']}; "
        f"AlgDesign {out['AlgDesign']}; Python {out['python']}; torch {out['torch']}; CPU: {out['cpu']}.",
        f"Verdicts: **MATCH {counts['MATCH']}, NO MATCH {counts['NO MATCH']}, CERT_VIOLATED {counts['CERT_VIOLATED']}, R_ERROR {counts['R_ERROR']}** "
        f"({len(rows)} problems); total R seconds (`elapsed`): {total_r:.4f}s.",
        "",
        "| id | m | p | r_m | r_p | criterion | r_value | torchoed_value | efficiency_bound | ratio | elapsed | support_size | verdict |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *[
            f"| {r['id']} | {r['m']} | {r['p']} | {r['r_m']} | {r['r_p']} | {r['criterion']} | "
            f"{fmt(r['r_value'])} | {r['torchoed_value']:.12g} | {r['efficiency_bound']:.12g} | "
            f"{fmt(r['ratio'])} | {r['elapsed']:.12g} | {r['support_size']} | {r['verdict']} |"
            for r in rows
        ],
    ]
    (DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"counts={counts}; total_r_seconds={total_r:.4f}s; summary_lines={len(lines)}")


if __name__ == "__main__":
    main()
