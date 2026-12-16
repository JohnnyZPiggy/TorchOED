"""Write website/oedbench.md from reports/i1-catalogue/catalogue.json."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "reports/i1-catalogue/catalogue.json"
GRID = "reports/i1-catalogue-grid/catalogue.json"
BALL = "reports/i1-catalogue-ball/catalogue.json"
BALL_CERT = "reports/i1-catalogue-ball-cert/results.json"
SIMPLEX_CERT = "reports/i1-catalogue-simplex-cert/results.json"
ROBUST = "reports/i1-catalogue-robust/catalogue.json"
R_RUNNERS = (
    ("od_REX", "OptimalDesign", "reports/i1-catalogue-grid-r/results.json", "reports/i1-catalogue-grid-r/summary.md"),
    ("optFederov approximate", "AlgDesign", "reports/i1-catalogue-grid-algdesign/results.json", "reports/i1-catalogue-grid-algdesign/summary.md"),
)
R_RUNNERS_BALL = (
    ("od_REX t.max = 60", "OptimalDesign", "reports/i1-catalogue-ball-r/results.json", "reports/i1-catalogue-ball-r/summary.md"),
    ("optFederov approximate (ball)", "AlgDesign", "reports/i1-catalogue-ball-algdesign/results.json", "reports/i1-catalogue-ball-algdesign/summary.md"),
)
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
    for heading, intro, path, label in (
        ("## Finite-candidate catalogue v1",
         "D-, A- and I-optimal approximate designs on finite candidate sets: 3-level grids {−1, 0, 1}^k "
         "(linear, interaction and quadratic models) and {q, 4} simplex lattices (Scheffé linear and "
         "quadratic models). Each design carries the equivalence-theorem lower bound on its efficiency "
         "relative to the best design on the same candidate set, rounded down to 9 decimals.",
         GRID, "Catalogue v1"),
        ("## Catalogue v2: ball grid",
         "D-, A- and I-optimal approximate designs on 5-level grid points inside the unit ball, "
         "k = 2–6, linear / interaction / quadratic models.",
         BALL, "Catalogue v2"),
    ):
        g = json.loads((ROOT/path).read_text(encoding="utf-8"))
        lines += ["", heading, "", intro, "",
                  "| id | m | p | criterion | value | efficiency ≥ | support points |",
                  "|---|---:|---:|---|---:|---:|---:|"]
        for e in g["entries"]:
            done = e["status"] == "PASS"
            value = f"{e['value']:.10g}" if done else "NOT_RUN"
            bound = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if done else "—"
            lines.append(f"| {e['id']} | {e['m']} | {e['p']} | {e['criterion']} | {value} | {bound} | "
                         f"{len(e.get('support', []))} |")
        lines += ["", f"{label} run: source `{g['git_sha'][:12]}`, {g['cpu']}, Python {g['python']}, "
                  f"torch {g['torch']}, threads {g['threads']}, {g['total_seconds']:.0f} s. "
                  "Certificates hold on the finite candidate set, not on the continuous region. "
                  f"Supports and weights: [{path}]({BLOB}{path})."]
    for heading, runners in (
        ("## External R runners on catalogue v1", R_RUNNERS),
        ("## External R runners on catalogue v2 (ball grid)", R_RUNNERS_BALL),
    ):
        lines += ["", heading, "",
                  "| runner | package | R | run id | source | MATCH | NO MATCH | CERT_VIOLATED | R_ERROR |",
                  "|---|---|---|---|---|---:|---:|---:|---:|"]
        for label, pkg, path, _ in runners:
            r = json.loads((ROOT/path).read_text(encoding="utf-8"))
            c = r["counts"]
            lines.append(f"| {label} | {pkg} {r[pkg]} | {r['R_version']} | {r['run_id']} | `{r['source_sha'][:12]}` | "
                         f"{c.get('MATCH', 0)} | {c.get('NO MATCH', 0)} | {c.get('CERT_VIOLATED', 0)} | {c.get('R_ERROR', 0)} |")
        summaries = " · ".join(f"[{label} summary]({BLOB}{summary})" for label, _, _, summary in runners)
        lines += ["", "MATCH: efficiency ratio ≥ 1 − 1e-6 against the certified TorchOED design; "
                  f"CERT_VIOLATED: the R design exceeds the certified bound beyond 1e-9 relative. {summaries}."]
    bc = json.loads((ROOT/BALL_CERT).read_text(encoding="utf-8"))
    lines += ["", "## Grid-free certificates on the continuous unit ball (catalogue v2, quadratic)", "",
              "| id | criterion | depth | value | grid efficiency bound | continuous-ball efficiency bound | seconds |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for e in bc["entries"]:
        done = e["status"] == "PASS"
        val = f"{e['value']:.10g}" if done else "NOT_RUN"
        gb = f"{math.floor(e['catalogue_efficiency_bound']*1e9)/1e9:.9f}" if done else "NOT_RUN"
        bb = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if done else "NOT_RUN"
        sec = f"{e['seconds']:.3g}" if done else "NOT_RUN"
        lines.append(f"| `{e['id']}` | {e['criterion']} | {e['depth']} | {val} | {gb} | {bb} | {sec} |")
    bc_sum = "reports/i1-catalogue-ball-cert/summary.md"
    lines += ["", f"Float64 Bernstein bounds on the unit ball (P4 gate §173), not interval certificates; "
              f"run: source `{bc['git_sha'][:12]}`, {bc['cpu']}, torch {bc['torch']}, "
              f"threads {bc['threads']}, {bc['total_seconds']:.0f} s. [summary.md]({BLOB}{bc_sum})."]
    sc = json.loads((ROOT/SIMPLEX_CERT).read_text(encoding="utf-8"))
    lines += ["", "## Grid-free certificates on the continuous simplex (catalogue v1, Scheffé quadratic)", "",
              "| id | criterion | q | depth | value | lattice efficiency bound | continuous-simplex efficiency bound | seconds | note |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for e in sc["entries"]:
        done = e["status"] == "PASS"
        depth = str(e["depth"]) if done else "NOT_RUN"
        val = f"{e['value']:.10g}" if done else "NOT_RUN"
        lb = f"{math.floor(e['catalogue_efficiency_bound']*1e9)/1e9:.9f}"
        sb = f"{math.floor(e['efficiency_bound']*1e9)/1e9:.9f}" if done else "NOT_RUN"
        sec = f"{e['seconds']:.3g}" if done else "NOT_RUN"
        note = "" if done else e["reason"]
        lines.append(f"| `{e['id']}` | {e['criterion']} | {e['q']} | {depth} | {val} | {lb} | {sb} | {sec} | {note} |")
    sc_sum = "reports/i1-catalogue-simplex-cert/summary.md"
    lines += ["", f"Float64 Bernstein bounds on the standard simplex (P4 gate §173), not interval certificates; "
              f"the A criterion is basis-dependent and is not run; "
              f"run: source `{sc['git_sha'][:12]}`, {sc['cpu']}, torch {sc['torch']}, "
              f"threads {sc['threads']}, {sc['total_seconds']:.0f} s. [summary.md]({BLOB}{sc_sum})."]
    rc = json.loads((ROOT/ROBUST).read_text(encoding="utf-8"))
    renv = rc["environment"]
    lines += ["", "## Robust D-maximin over parameter boxes", "",
              "Float64 box-maximin D-efficiency bounds over the candidate grid and continuous parameter box "
              "(P9 gate §281 log-parameter mode for Michaelis-Menten and exponential decay), not interval certificates. "
              "The true maximin D-efficiency over the candidate grid and the whole parameter box lies in [exp(L), exp(U)].", "",
              "| id | model | mode | box | [exp(L), exp(U)] | rescore | published | boxes |",
              "|---|---|---|---|---|---:|---:|---:|"]
    for e in rc["entries"]:
        pub = f"{e['published']:.6f}" if e["published"] is not None else "—"
        lines.append(f"| `{e['id']}` | {e['model']} | {e['mode']} | `{e['box']}` | "
                     f"`[{e['lower_exp']:.6f}, {e['upper_exp']:.6f}]` | {e['rescore']:.6f} | {pub} | {e['boxes']} |")
    rc_sum = "reports/i1-catalogue-robust/summary.md"
    lines += ["", f"Run: source `{renv['source'][:12]}`, {renv['cpu']}, Python {renv['python']}, "
              f"torch {renv['torch']}, threads {renv['threads']}. "
              f"[{ROBUST}]({BLOB}{ROBUST}) · [summary.md]({BLOB}{rc_sum})."]
    text = "\n".join(lines)+"\n"
    (ROOT/PAGE).write_text(text, encoding="utf-8", newline="\n")
    return text


if __name__ == "__main__":
    main()
