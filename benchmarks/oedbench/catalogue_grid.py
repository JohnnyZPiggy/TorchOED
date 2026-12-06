"""Certified finite-candidate cube-grid and simplex-lattice D/A/I catalogue."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from torchoed import (approximate_design, full_factorial, polynomial_features,
                      scheffe_features, simplex_lattice)

ROOT = Path(__file__).resolve().parents[2]
OUT = "reports/i1-catalogue-grid/catalogue.json"
CERT = "equivalence-theorem efficiency bound on the finite candidate set, float64"


def problems() -> list[dict]:
    items = [dict(id=f"grid3-k{k}-{m}-{c}", family="cube-grid3", k=k, model=m, criterion=c)
             for k in range(2, 9) for m in ("linear", "interaction", "quadratic") for c in ("D", "A", "I")]
    items += [dict(id=f"simplex4-q{q}-scheffe-{m}-{c}", family="simplex-lattice4", k=q, model=m, criterion=c)
              for q in range(3, 9) for m in ("linear", "quadratic") for c in ("D", "A", "I")]
    return items


def ball_problems() -> list[dict]:
    return [dict(id=f"ball5-k{k}-{m}-{c}", family="ball-grid5", k=k, model=m, criterion=c)
            for k in range(2, 7) for m in ("linear", "interaction", "quadratic") for c in ("D", "A", "I")]


def features(family: str, k: int, model: str, points: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if family in ("cube-grid3", "ball-grid5"):
        if points is None:
            if family == "cube-grid3":
                X = full_factorial([3] * k).to(torch.float64) - 1
            else:
                X = (full_factorial([5] * k).to(torch.float64) - 2) / 2
                X = X[(X ** 2).sum(1) <= 1 + 1e-12]
        else:
            X = points
        F = polynomial_features(X, 1 if model == "linear" else 2)
        if model == "interaction":
            F = torch.cat((F[:, :1 + k], F[:, 1 + 2 * k:]), dim=1)
        return X, F
    X = simplex_lattice(k, 4, max_elements=4_000_000) if points is None else points
    return X, scheffe_features(X, model)


def solve(problem: dict, tol: float = 1e-6) -> dict:
    X, F = features(problem["family"], problem["k"], problem["model"])
    B = F.mT @ F / len(F) if problem["criterion"] == "I" else None
    if B is not None:
        B = 0.5 * (B + B.mT)
    t0 = time.perf_counter()
    res = approximate_design(F, problem["criterion"], B=B, tol=tol)
    sec = time.perf_counter() - t0
    w = res["weights"]
    idx = torch.nonzero(w > 0, as_tuple=True)[0].tolist()
    support = [dict(point=X[i].tolist(), weight=float(w[i])) for i in idx]
    return dict(problem, m=int(F.shape[0]), p=int(F.shape[1]), status="PASS",
                value=float(res["value"]), efficiency_bound=float(res["efficiency_bound"]),
                iterations=int(res["iterations"]), seconds=sec, support=support, certificate=CERT)


def main(items: list[dict] | None = None, out: str = OUT) -> dict:
    started = time.monotonic()
    cpu = (subprocess.check_output(["powershell", "-NoProfile", "-Command",
           "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
           if sys.platform == "win32" else platform.processor())
    data = dict(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                cpu=cpu, python=platform.python_version(), torch=torch.__version__,
                threads=torch.get_num_threads(), tol=1e-6, total_seconds=0., entries=[])
    path = ROOT / out
    path.parent.mkdir(parents=True, exist_ok=True)
    for prob in problems() if items is None else items:
        if time.monotonic() - started >= 1500:
            _, F = features(prob["family"], prob["k"], prob["model"])
            entry = dict(prob, m=int(F.shape[0]), p=int(F.shape[1]), status="NOT_RUN",
                         reason="1500s wall budget exhausted", certificate=CERT)
        else:
            entry = solve(prob, tol=data["tol"])
        data["entries"].append(entry)
        data["total_seconds"] = time.monotonic() - started
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(entry["id"], entry["status"], f"{entry.get('seconds', 0):.3f}s", flush=True)
    lines = ["| id | m | p | value | efficiency bound | support size | seconds |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in data["entries"]:
        val = f"{r['value']:.12g}" if r["status"] == "PASS" else "NOT_RUN"
        bnd = f"{r['efficiency_bound']:.12f}" if r["status"] == "PASS" else "-"
        sec = f"{r['seconds']:.4f}" if r["status"] == "PASS" else "-"
        lines.append(f"| {r['id']} | {r['m']} | {r['p']} | {val} | {bnd} | {len(r.get('support', []))} | {sec} |")
    lines += ["", f"git_sha {data['git_sha']}; CPU {cpu}; Python {data['python']}; "
              f"torch {data['torch']}; threads {data['threads']}; total {data['total_seconds']:.6f}s. "
              "Certificates hold on the finite candidate set, not on the continuous region."]
    path.with_name("README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ball":
        main(ball_problems(), "reports/i1-catalogue-ball/catalogue.json")
    else:
        main()
