"""Grid-free simplex_certificate evaluation of the 18 simplex-lattice4 quadratic catalogue designs."""
import json, platform, subprocess, sys, time
from pathlib import Path

import torch
from torchoed import polynomial_features, simplex_certificate, simplex_lattice

ROOT = Path(__file__).resolve().parents[2]
CAT_PATH = ROOT / "reports/i1-catalogue-grid/catalogue.json"
OUT_DIR = ROOT / "reports/i1-catalogue-simplex-cert"


def _depth(k: int) -> int:
    return 4 if k == 2 else (3 if k == 3 else 2)


def eval_entry(entry: dict) -> dict:
    q, crit = int(entry["k"]), entry["criterion"]
    k, d = q - 1, _depth(int(entry["k"]) - 1)
    X = torch.tensor([s["point"][:k] for s in entry["support"]], dtype=torch.float64)
    w = torch.tensor([s["weight"] for s in entry["support"]], dtype=torch.float64)
    B = None
    if crit == "I":
        F = polynomial_features(simplex_lattice(q, 4)[:, :k], 2)
        B = F.mT @ F / len(F)
        B = 0.5 * (B + B.mT)
    t0 = time.perf_counter()
    res = simplex_certificate(X, w, crit, B=B, depth=d)
    return dict(id=entry["id"], q=q, k=k, criterion=crit, depth=d, status="PASS",
                catalogue_value=float(entry["value"]), value=float(res["value"]),
                upper=float(res["upper"]), efficiency_bound=float(res["efficiency_bound"]),
                catalogue_efficiency_bound=float(entry["efficiency_bound"]), seconds=time.perf_counter() - t0)


def write_summary(data: dict) -> None:
    lines = [
        "# I1 Simplex-Lattice Catalogue — Grid-Free `simplex_certificate` Results", "",
        f"Commit `{data['git_sha'][:8]}` · CPU: {data['cpu']} · Python {data['python']} · PyTorch {data['torch']} · threads: {data['threads']} · total: {data['total_seconds']:.2f} s.", "",
        "| ID | q | k | Crit | Depth | Status | Cat. Value | Cert. Value | Upper | Simplex Eff. Bound | Lattice Eff. Bound | Seconds |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["entries"]:
        if r["status"] == "PASS":
            lines.append(f"| {r['id']} | {r['q']} | {r['k']} | {r['criterion']} | {r['depth']} | PASS | {r['catalogue_value']:.8f} | {r['value']:.8f} | {r['upper']:.8f} | {r['efficiency_bound']:.6f} | {r['catalogue_efficiency_bound']:.6f} | {r['seconds']:.2f} |")
        else:
            d_str = str(r["depth"]) if r["depth"] is not None else "—"
            lines.append(f"| {r['id']} | {r['q']} | {r['k']} | {r['criterion']} | {d_str} | NOT_RUN ({r['reason']}) | {r['catalogue_value']:.8f} | — | — | — | {r['catalogue_efficiency_bound']:.6f} | {r['seconds']:.2f} |")
    lines += ["", "Float64 Bernstein bounds (P4 gate §173), not interval certificates; gap O(4^-depth); A not run (basis-dependent).", ""]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> dict:
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    entries = [e for e in cat["entries"] if e.get("family") == "simplex-lattice4" and e.get("model") == "quadratic"]
    if len(sys.argv) == 3 and sys.argv[1] == "--row":
        print(json.dumps(eval_entry(next(e for e in entries if e["id"] == sys.argv[2]))))
        return {}
    cpu = (subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
           if sys.platform == "win32" else platform.processor())
    t_all, rows = time.perf_counter(), []
    for e in entries:
        q, crit = int(e["k"]), e["criterion"]
        k = q - 1
        if k > 6 or crit == "A":
            reason = "k = 7 exceeds simplex_certificate's k ≤ 6" if k > 6 else "A-criterion is basis-dependent (Scheffé vs polynomial_features)"
            row = dict(id=e["id"], q=q, k=k, criterion=crit, depth=None, status="NOT_RUN", reason=reason,
                       catalogue_value=float(e["value"]), catalogue_efficiency_bound=float(e["efficiency_bound"]), seconds=0.0)
        else:
            t0 = time.perf_counter()
            try:
                out = subprocess.check_output([sys.executable, __file__, "--row", e["id"]], timeout=600, text=True)
                row = json.loads(out.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                row = dict(id=e["id"], q=q, k=k, criterion=crit, depth=_depth(k), status="NOT_RUN", reason="exceeded 600s CPU row limit",
                           catalogue_value=float(e["value"]), catalogue_efficiency_bound=float(e["efficiency_bound"]), seconds=time.perf_counter() - t0)
        rows.append(row)
        print(row["id"], row["status"], f"{row['seconds']:.2f}s", row.get("efficiency_bound"), flush=True)
    data = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                cpu=cpu, python=platform.python_version(), torch=torch.__version__,
                threads=torch.get_num_threads(), total_seconds=time.perf_counter() - t_all, entries=rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write_summary(data)
    return data


if __name__ == "__main__":
    main()
