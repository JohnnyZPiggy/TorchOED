"""Generate deterministic CSV data for L14 pgfplots figures (stdlib only)."""

from __future__ import annotations
import csv
import json
import math
import statistics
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


GROUPS = [
    ("banking77", "500", "reports/s-rq1-diagnostics/results.json", 1),
    ("banking77", "2000", "reports/s-rq1-diagnostics/results.json", 2),
    ("clinc150", "500", "reports/s-rq1-diagnostics/results.json", 3),
    ("clinc150", "2000", "reports/s-rq1-diagnostics/results.json", 4),
    ("dbpedia14", "500", "reports/s-rq1-prospective/results.json", 5),
    ("dbpedia14", "2000", "reports/s-rq1-prospective/results.json", 6),
    ("ledgar", "500", "reports/s-rq1-prospective-3/results.json", 7),
    ("ledgar", "2000", "reports/s-rq1-prospective-3/results.json", 8),
]


def main() -> None:
    cache: dict[str, dict] = {}

    def get(rel: str) -> dict:
        if rel not in cache:
            cache[rel] = load_json(rel)
        return cache[rel]

    # Figure 1: Accuracy gap to random (pp) with random_se error bars
    logdet_rows, div_rows = [], []
    smol_logdet_pts, smol_div_pts = [], []
    for ds, k, rel, idx in GROUPS:
        cell = get(rel)["datasets"][ds]["cells"][k]
        rmean = float(cell["random_summary"]["held_out_mean"])
        rse = float(cell["random_summary"]["held_out_se"])
        ld = cell["logdet"]
        dv = cell["diversity"]
        ld_gap = 100.0 * (float(ld["held_out_acc"]) - rmean)
        dv_gap = 100.0 * (float(dv["held_out_acc"]) - rmean)
        se_pp = 100.0 * rse
        logdet_rows.append([f"{idx - 0.24:.2f}", f"{ld_gap:.6f}", f"{se_pp:.6f}"])
        div_rows.append([f"{idx + 0.00:.2f}", f"{dv_gap:.6f}", f"{se_pp:.6f}"])
        smol_logdet_pts.append([f"{float(ld['D4_lev_ratio']):.6f}", f"{ld_gap:.6f}"])
        smol_div_pts.append([f"{float(dv['D4_lev_ratio']):.6f}", f"{dv_gap:.6f}"])

    # v_opt on BANKING77 from reports/p14-w87-v/results.json (3 random seeds)
    p14v = get("reports/p14-w87-v/results.json")["runs"]
    vopt_rows = []
    for k, idx in (("500", 1), ("2000", 2)):
        r_accs = [float(r["held_out_acc"]) for r in p14v if str(r["k"]) == k and r["method"] == "random"]
        v_acc = float(next(r for r in p14v if str(r["k"]) == k and r["method"] == "v_opt")["held_out_acc"])
        rmean = statistics.mean(r_accs)
        rse = statistics.stdev(r_accs) / math.sqrt(len(r_accs))
        vopt_rows.append([f"{idx + 0.24:.2f}", f"{100.0 * (v_acc - rmean):.6f}", f"{100.0 * rse:.6f}"])

    write_csv("fig1_failure_logdet.csv", ["x", "gap_pp", "se_pp"], logdet_rows)
    write_csv("fig1_failure_diversity.csv", ["x", "gap_pp", "se_pp"], div_rows)
    write_csv("fig1_failure_vopt.csv", ["x", "gap_pp", "se_pp"], vopt_rows)

    # Figure 2: Repairs gap to random or strat_random (pp)
    strat = get("reports/s-rq1-stratified/results.json")["datasets"]
    norm = get("reports/s-rq1-normalized/results.json")["datasets"]
    cap = get("reports/s-rq1-leverage-cap/results.json")["datasets"]
    r_ld, r_prop, r_unit, r_cap = [], [], [], []
    for ds, k, rel, idx in GROUPS:
        cell = get(rel)["datasets"][ds]["cells"][k]
        rmean = float(cell["random_summary"]["held_out_mean"])
        r_ld.append([f"{idx - 0.27:.2f}", f"{100.0 * (float(cell['logdet']['held_out_acc']) - rmean):.6f}"])
        if ds in strat:
            sc = strat[ds]["cells"][k]
            smean = float(sc["strat_random_summary"]["held_out_mean"])
            r_prop.append([f"{idx - 0.09:.2f}", f"{100.0 * (float(sc['logdet_prop']['held_out_acc']) - smean):.6f}"])
        if ds in norm:
            nc = norm[ds]["cells"][k]
            nmean = float(nc["random_summary"]["held_out_mean"])
            r_unit.append([f"{idx + 0.09:.2f}", f"{100.0 * (float(nc['logdet_unit']['held_out_acc']) - nmean):.6f}"])
        cc = cap[ds]["cells"][k]
        cmean = float(cc["random_summary"]["held_out_mean"])
        r_cap.append([f"{idx + 0.27:.2f}", f"{100.0 * (float(cc['logdet_cap']['held_out_acc']) - cmean):.6f}"])

    write_csv("fig2_repairs_logdet.csv", ["x", "gap_pp"], r_ld)
    write_csv("fig2_repairs_prop.csv", ["x", "gap_pp"], r_prop)
    write_csv("fig2_repairs_unit.csv", ["x", "gap_pp"], r_unit)
    write_csv("fig2_repairs_cap.csv", ["x", "gap_pp"], r_cap)

    # Figure 3: D4 leverage ratio vs gap scatter (SmolLM2-135M + all-MiniLM-L6-v2)
    b2 = get("reports/s-rq1-backbone2/results.json")["datasets"]
    mini_ld, mini_dv = [], []
    for ds in ("banking77", "ledgar"):
        for k in ("500", "2000"):
            c = b2[ds]["cells"][k]
            rmean = float(c["random_summary"]["held_out_mean"])
            mini_ld.append([f"{float(c['logdet']['D4_lev_ratio']):.6f}", f"{100.0 * (float(c['logdet']['held_out_acc']) - rmean):.6f}"])
            mini_dv.append([f"{float(c['diversity']['D4_lev_ratio']):.6f}", f"{100.0 * (float(c['diversity']['held_out_acc']) - rmean):.6f}"])

    write_csv("fig3_diag_smol_logdet.csv", ["d4", "gap_pp"], smol_logdet_pts)
    write_csv("fig3_diag_smol_div.csv", ["d4", "gap_pp"], smol_div_pts)
    write_csv("fig3_diag_minilm_logdet.csv", ["d4", "gap_pp"], mini_ld)
    write_csv("fig3_diag_minilm_div.csv", ["d4", "gap_pp"], mini_dv)


if __name__ == "__main__":
    main()
