"""Generate deterministic CSV data for L11 pgfplots figures (stdlib only)."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def write_csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def ecdf_rows(values: list[float]) -> list[list[str]]:
    vals = sorted(values)
    n = len(vals)
    rows: list[list[str]] = [[f"{vals[0]:.10f}", "0.0000000000"]]
    for i, v in enumerate(vals, start=1):
        rows.append([f"{v:.10f}", f"{i / n:.10f}"])
    return rows


def main() -> None:
    # Figure 1(a): Theorem 1 (gate §298(b)) upper bound for integer k in [8, 128]
    bound_rows = []
    for k in range(8, 129):
        num = 1.0 / (2.0 * k) - 1.0 + math.log(2.0 * k)
        den = k - 1.0 - math.log(k) - 2.0 * math.log(2.0) - 1.5
        bound_rows.append([str(k), f"{num / den:.10f}"])
    write_csv("fig1_bound.csv", ["k", "bound"], bound_rows)

    # Gate §298(d) 40-digit mpmath quadrature points
    write_csv(
        "fig1_quad.csv",
        ["k", "r"],
        [["8", "0.37296"], ["16", "0.20421"], ["32", "0.11529"]],
    )

    # Figure 1(b): Gate §298(c) finite-p ratios for the §290(a) family
    write_csv(
        "fig1_finite_p.csv",
        ["log10p", "r"],
        [
            ["-3", "0.4606"],
            ["-6", "0.2732"],
            ["-9", "0.2069"],
            ["-12", "0.1731"],
            ["-30", "0.1136"],
            ["-100", "0.0958"],
        ],
    )

    # Figure 2: Exact regret map from reports/s-rq2-nonuniform/results.json
    nu = json.loads((ROOT / "reports/s-rq2-nonuniform/results.json").read_text(encoding="utf-8"))
    per_p = sorted(nu["per_p"].values(), key=lambda item: float(item["p"]))
    regret_rows = [
        [
            f"{float(r['p']):.10g}",
            f"{float(r['min_r']):.10f}",
            f"{float(r['q01_r']):.10f}",
            f"{float(r['guarantee']):.10f}",
            f"{float(r['median_cert_over_r']):.10f}",
        ]
        for r in per_p
    ]
    write_csv(
        "fig2_regret_map.csv",
        ["p", "min_r", "q01_r", "guarantee", "median_cert_over_r"],
        regret_rows,
    )

    # Figure 3: ECDFs from cert6 (§326-§331 combined/final) and cert (§326 only)
    c6 = json.loads((ROOT / "reports/s-rq2-small-n-cert6/results.json").read_text(encoding="utf-8"))
    c1 = json.loads((ROOT / "reports/s-rq2-small-n-cert/results.json").read_text(encoding="utf-8"))
    for d in (1, 2, 4, 8):
        final_d = [float(r["final_over_r"]) for r in c6["rows"] if int(r["D"]) == d]
        comb_d = [float(r["comb_over_r"]) for r in c6["rows"] if int(r["D"]) == d]
        cert1_d = [float(r["rho_over_r"]) for r in c1["rows"] if int(r["D"]) == d]
        write_csv(f"fig3_final_d{d}.csv", ["x", "cdf"], ecdf_rows(final_d))
        write_csv(f"fig3_comb_d{d}.csv", ["x", "cdf"], ecdf_rows(comb_d))
        write_csv(f"fig3_cert_d{d}.csv", ["x", "cdf"], ecdf_rows(cert1_d))

    # R5: Combined bound restricted to non-§330 sources (cert, cert2, cert3, plus cert5 on D >= 4)
    def _row_key(row: dict) -> tuple[int, int, int, float, int]:
        return (int(row["family"]), int(row["T"]), int(row["d"]), float(row["p"]), int(row["N"]))

    src_maps = {
        name: {
            _row_key(row): row
            for row in json.loads(
                (ROOT / f"reports/s-rq2-small-n-{name}/results.json").read_text(encoding="utf-8")
            )["rows"]
        }
        for name in ("cert", "cert2", "cert3", "cert5")
    }
    no330_over_r: list[float] = []
    max_gain_330 = 0.0
    n_330_wins = 0
    for row in c6["rows"]:
        key = _row_key(row)
        d_val = int(row["D"])
        r_hat = float(row["r_hat"])
        cands = [
            float(src_maps["cert"][key]["rho_cert"]),
            float(src_maps["cert2"][key]["rho_cert"]),
            float(src_maps["cert3"][key]["rho_cert"]),
        ]
        if d_val >= 4:
            cands.append(float(src_maps["cert5"][key]["rho_cert"]))
        ratio_no330 = max(cands) / r_hat if r_hat > 0.0 else 1.0
        no330_over_r.append(ratio_no330)
        if row["final_src"] in ("cert4", "cert6"):
            n_330_wins += 1
        max_gain_330 = max(max_gain_330, float(row["final_over_r"]) - ratio_no330)
    print(
        f"non-330 combined (n={len(no330_over_r)}): "
        f"min={min(no330_over_r):.6f}, median={statistics.median(no330_over_r):.6f}, "
        f"330_wins={n_330_wins}, max_gain_330={max_gain_330:.6f}"
    )


if __name__ == "__main__":
    main()
