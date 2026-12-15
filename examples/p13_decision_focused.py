"""Decision-focused OED on the frozen P13 cases: random vs max-EIG vs max-net-EVSI (§254) and robust EVSI brackets (§261)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.p13.cases import cases
from torchoed import evsi
from torchoed.criteria.decision import robust_evsi

ROBUST_SPECS = (("tv", 0.05), ("tv", 0.1), ("kl", 0.02), ("kl", 0.05))


def _eig_nats(prior: torch.Tensor, lik: torch.Tensor) -> float:
    joint = prior[:, None] * lik
    marg = joint.sum(dim=0)
    prod = prior[:, None] * marg[None, :]
    pos = joint > 0
    return float((joint[pos] * (joint[pos].log() - prod[pos].log())).sum())


def _repeat_pair_lik(lik: torch.Tensor) -> torch.Tensor:
    return (lik[:, :, None] * lik[:, None, :]).reshape(lik.shape[0], -1)


def main() -> None:
    check_cmd = [sys.executable, str(ROOT / "benchmarks" / "p13" / "cases.py"), "--check"]
    res = subprocess.run(check_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"Frozen P13 case check failed:\n{res.stdout}{res.stderr}")
    print(res.stdout.strip())
    print(
        f"Environment: Python {platform.python_version()}, PyTorch {torch.__version__}, "
        f"OS {platform.platform()}, threads={torch.get_num_threads()} (CPUs={os.cpu_count()})\n"
    )

    labels_map = {
        "P13-C1": ["d0 (r=0)", "d1 (r=2)", "d2 (r=5)"],
        "P13-C2": ["d0 (p=3)", "d1 (p=6)", "d2 (both)"],
        "P13-C3": ["d0", "d1", "d2"],
    }

    for case_id, description, prior, utility, tests, costs in cases():
        print(f"### {case_id} — {description}")
        rows = []
        base = evsi(prior, tests, utility, cost=costs, repeats=1)
        for idx, P in enumerate(tests):
            name = labels_map[case_id][idx]
            rows.append(
                {
                    "label": f"{name}, rep=1",
                    "cost": float(costs[idx]),
                    "eig": _eig_nats(prior, P),
                    "gross": float(base["gross"][idx]),
                    "net": float(base["net"][idx]),
                    "regret": float(base["regret"][idx]),
                    "lik": P,
                }
            )
            if case_id in ("P13-C1", "P13-C2"):
                P2 = _repeat_pair_lik(P)
                r2 = evsi(prior, P2, utility, cost=float(costs[idx]) * 2.0, repeats=1)
                rows.append(
                    {
                        "label": f"{name}, rep=2",
                        "cost": float(costs[idx]) * 2.0,
                        "eig": _eig_nats(prior, P2),
                        "gross": float(r2["gross"][0]),
                        "net": float(r2["net"][0]),
                        "regret": float(r2["regret"][0]),
                        "lik": P2,
                    }
                )

        print("| Experiment | Cost | EIG (nats) | Gross EVSI | Net EVSI | Regret |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| {r['label']} | {r['cost']:.2f} | {r['eig']:.6f} | "
                f"{r['gross']:.6f} | {r['net']:.6f} | {r['regret']:.6f} |"
            )

        best_row = max(rows, key=lambda r: r["net"])
        eig_row = max(rows, key=lambda r: r["eig"])
        rand_net = sum(r["net"] for r in rows) / len(rows)

        print("\n| Rule | Choice | Cost | Realized Net EVSI | Gap to Best |")
        print("|---|---|---:|---:|---:|")
        print(
            f"| Random (uniform) | uniform over {len(rows)} | — | "
            f"{rand_net:.6f} | {best_row['net'] - rand_net:.6f} |"
        )
        print(
            f"| Max EIG | {eig_row['label']} | {eig_row['cost']:.2f} | "
            f"{eig_row['net']:.6f} | {best_row['net'] - eig_row['net']:.6f} |"
        )
        print(
            f"| Max Net EVSI | {best_row['label']} | {best_row['cost']:.2f} | "
            f"{best_row['net']:.6f} | {0.0:.6f} |"
        )
        print("\n| Experiment | Ambiguity | Nominal Gross EVSI | Robust Bracket [lower, upper] | Width | Iterations |")
        print("|---|---|---:|---:|---:|---:|")
        liks = [r["lik"] for r in rows]
        for amb, rad in ROBUST_SPECS:
            rob = robust_evsi(prior, liks, utility, ambiguity=amb, radius=rad, tol=1e-4, max_iter=2000)
            amb_label = f"TV eps={rad:g}" if amb == "tv" else f"KL rho={rad:g}"
            for i, r in enumerate(rows):
                lo = float(rob["gross_lower"][i])
                hi = float(rob["gross_upper"][i])
                it = int(rob["iterations"][i])
                print(
                    f"| {r['label']} | {amb_label} | {r['gross']:.6f} | "
                    f"[{lo:.6f}, {hi:.6f}] | {hi - lo:.6f} | {it} |"
                )
        print()


if __name__ == "__main__":
    main()
