"""Generate deterministic CSV data for L07 pgfplots figures (stdlib only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def write_csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    # Figure 1: 1 - ratio_bound_certified at m = 10^6 from merged results.json only.
    # S1-M2 D and A from reports/l07-fullset-audit/results.json (B8); S1-M2 I from reports/s1-maximin-i/results.json (#2281).
    audit = load_json("reports/l07-fullset-audit/results.json")
    s1_m2_d = next(
        r for r in audit["runs"] if r["case"] == "S1-M2" and r["criterion"] == "D"
    )
    s1_m2_a = next(
        r for r in audit["runs"] if r["case"] == "S1-M2" and r["criterion"] == "A"
    )
    mi = load_json("reports/s1-maximin-i/results.json")
    s1_m2_i = next(
        r for r in mi["runs"] if r["case"] == "S1-M2" and r["screen"] is True
    )
    write_csv(
        "fig1_cert_gap.csv",
        ["idx", "label", "ratio_bound_certified", "gap"],
        [
            [
                "1",
                "S1-M2 D (B8)",
                f"{float(s1_m2_d['ratio_bound_certified']):.16f}",
                f"{1.0 - float(s1_m2_d['ratio_bound_certified']):.10e}",
            ],
            [
                "2",
                "S1-M2 A (B8)",
                f"{float(s1_m2_a['ratio_bound_certified']):.16f}",
                f"{1.0 - float(s1_m2_a['ratio_bound_certified']):.10e}",
            ],
            [
                "3",
                "S1-M2 I (\\#2281)",
                f"{float(s1_m2_i['ratio_bound_certified']):.16f}",
                f"{1.0 - float(s1_m2_i['ratio_bound_certified']):.10e}",
            ],
        ],
    )

    # Figure 2: Screening wall-time ratios (screen=True/False and §332 head/pre)
    lazy = load_json("reports/s1-certified-lazy-gpu/results.json")
    lev2 = load_json("reports/s1-maximin-lev-screen2/results.json")
    ratios = lazy["ratios_screen_on_over_off"]
    pre_cases = {(c["case"], c["criterion"]): float(c["wall_s"]) for c in lev2["pre"]["cases"]}
    head_cases = {(c["case"], c["criterion"]): float(c["wall_s"]) for c in lev2["head"]["cases"]}
    fig2_rows = [
        ["1", "T4 D (\\S299)", f"{float(ratios['cuda_D']):.8f}"],
        ["2", "Xeon D (\\S299)", f"{float(ratios['cpu_D']):.8f}"],
        ["3", "T4 A (\\S302)", f"{float(ratios['cuda_A']):.8f}"],
        ["4", "Xeon A (\\S302)", f"{float(ratios['cpu_A']):.8f}"],
        ["5", "AMD A (\\S332 l/p)", f"{head_cases[('S1-M2', 'A')] / pre_cases[('S1-M2', 'A')]:.8f}"],
        ["6", "AMD I M1 (\\S332 l/p)", f"{head_cases[('S1-M1', 'I')] / pre_cases[('S1-M1', 'I')]:.8f}"],
    ]
    write_csv("fig2_screen_ratios.csv", ["idx", "label", "ratio"], fig2_rows)

    # Figure 3(a): T4 CUDA S1-M2 I wall times across two merged Colab sessions
    act = load_json("reports/s1-cuda-i-active-locals/results.json")["runs"]
    prf = load_json("reports/s1-cuda-i-seeded-profile/results.json")["runs"]
    t4_rows = [
        ["1", "base", f"{float(act['base_cuda']['wall_s']):.6f}", "s2327"],
        ["2", "active (2327)", f"{float(act['head_cuda']['wall_s']):.6f}", "s2327"],
        ["3", "active (2347)", f"{float(prf['sha_80afc352']['wall_s']):.6f}", "s2347"],
        ["4", "seeded", f"{float(prf['sha_f2d098ee']['wall_s']):.6f}", "s2347"],
        ["5", "plus s332", f"{float(prf['sha_main']['wall_s']):.6f}", "s2347"],
    ]
    write_csv("fig3_t4_wall.csv", ["idx", "stage", "wall_s", "session"], t4_rows)

    # Figure 3(b): AMD 1-thread CPU S1-M2 I seeded-round ratios
    cpu = load_json("reports/s1-maximin-i-seeded-locals/results.json")
    cpu_rows = [
        ["1", "Total wall", f"{float(cpu['ratios']['S1-M2_wall_head_over_base']):.8f}"],
        ["2", "Locals time", f"{float(cpu['ratios']['S1-M2_locals_head_over_base']):.8f}"],
    ]
    write_csv("fig3_cpu_seeded.csv", ["idx", "metric", "ratio"], cpu_rows)


if __name__ == "__main__":
    main()
