"""Write website/oedbench.md from reports/i1-catalogue/catalogue.json."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "reports/i1-catalogue/catalogue.json"
GRID = "reports/i1-catalogue-grid/catalogue.json"
PAGE = "website/oedbench.md"
BLOB = "https://github.com/JohnnyZPiggy/TorchOED/blob/main/"


def main() -> str:
    data = json.loads((ROOT/SOURCE).read_text(encoding="utf-8"))
    lines = ["# OEDBench certified design catalogue", "",
             "Continuous D-, A- and I-optimal designs for the full quadratic model on the cube [-1, 1]^k. "
             "Each design carries a certified lower bound on its efficiency relative to the best design "
             "on the cube (P4_GATE §166 Bernstein box bound), rounded down to 9 decimals.", "",
             "| id | k | criterion | value | efficiency ≥ | support points | source |",
             "|---|---:|---|---:|---:|---:|---|"]
    for e in data["entries"]:
        done = e["status"] == "PASS"
        value = f"{e['value']:.10g}" if done else "NOT_RUN"
        bound = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if done else "—"
        lines.append(f"| {e['id']} | {e['k']} | {e['criterion']} | {value} | {bound} | "
                     f"{len(e.get('support', []))} | {e['source_mode']} |")
    lines += ["", "`value` is log det M for D and −tr(B M⁻¹) for A and I (B = uniform cube moments for I). "
              "Bounds are float64 Bernstein bounds, not interval certificates. "
              "Rows marked reused are copied from an earlier committed run with its git SHA.", "",
              f"Catalogue run: source `{data['git_sha'][:12]}`, {data['cpu']}, Python {data['python']}, "
              f"torch {data['torch']}, threads {data['threads']}, {data['total_seconds']:.0f} s. "
              f"Supports, weights and provenance: [{SOURCE}]({BLOB}{SOURCE})."]
    g = json.loads((ROOT/GRID).read_text(encoding="utf-8"))
    lines += ["", "## Finite-candidate catalogue v1", "",
              "D-, A- and I-optimal approximate designs on finite candidate sets: 3-level grids {−1, 0, 1}^k "
              "(linear, interaction and quadratic models) and {q, 4} simplex lattices (Scheffé linear and "
              "quadratic models). Each design carries the equivalence-theorem lower bound on its efficiency "
              "relative to the best design on the same candidate set, rounded down to 9 decimals.", "",
              "| id | m | p | criterion | value | efficiency ≥ | support points |",
              "|---|---:|---:|---|---:|---:|---:|"]
    for e in g["entries"]:
        done = e["status"] == "PASS"
        value = f"{e['value']:.10g}" if done else "NOT_RUN"
        bound = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if done else "—"
        lines.append(f"| {e['id']} | {e['m']} | {e['p']} | {e['criterion']} | {value} | {bound} | "
                     f"{len(e.get('support', []))} |")
    lines += ["", f"Catalogue v1 run: source `{g['git_sha'][:12]}`, {g['cpu']}, Python {g['python']}, "
              f"torch {g['torch']}, threads {g['threads']}, {g['total_seconds']:.0f} s. "
              "Certificates hold on the finite candidate set, not on the continuous region. "
              f"Supports and weights: [{GRID}]({BLOB}{GRID})."]
    text = "\n".join(lines)+"\n"
    (ROOT/PAGE).write_text(text, encoding="utf-8", newline="\n")
    return text


if __name__ == "__main__":
    main()
