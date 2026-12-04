import json
import platform
from pathlib import Path
import torch
from torchoed import maximin_certificate, maximin_design

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CANDIDATES, KS = [0.1, 0.25, 0.4, 0.5, 0.75, 1.0], [0.5, 2.0]


def features(x: torch.Tensor, k: float) -> torch.Tensor:
    return torch.stack((x / (k + x), -x / (k + x).square()), -1)


def shared_metric_dense(F: torch.Tensor, w: torch.Tensor) -> tuple[float, list[float]]:
    effs = []
    for j, k in enumerate(KS):
        M_w = F[j].T @ (F[j] * w[:, None])
        X_loc = features(F.new_tensor([k / (2 * k + 1), 1.0]), k)
        effs.append(float((torch.linalg.det(M_w) / torch.linalg.det((X_loc.T @ X_loc) / 2.0)).sqrt()))
    return min(effs), effs


def main() -> None:
    F = torch.stack([features(torch.tensor(CANDIDATES, dtype=torch.float64), k) for k in KS])
    res = maximin_design(F, "D")
    w_t = res["weights"]
    r_w_t, effs_t = shared_metric_dense(F, w_t)
    cert_lam = maximin_certificate(F, w_t, "D", lam=res["lam"])["ratio_bound"] if "lam" in res else "NOT_RUN"
    r912 = json.loads((ROOT / "reports/w23-icaod-minimax-mm/r.json").read_text(encoding="utf-8"))
    p941 = json.loads((ROOT / "reports/w23-icaod-localdes-probe/probe.json").read_text(encoding="utf-8"))
    p957 = json.loads((ROOT / "reports/w23-icaod-minimax-free/probe.json").read_text(encoding="utf-8"))
    dx = max(abs(xi - xe) for r in p941["locally"] for xi, xe in zip(r["x"], [r["K"] / (2 * r["K"] + 1), 1.0], strict=True))
    dw = max(abs(wi - 0.5) for r in p941["locally"] for wi in r["weights"])
    out = {
        "source_sha": "28500d14a0badf12ebd18fde06a080a6617c0523", "cpu": "AMD Ryzen 7 4800H",
        "python": platform.python_version(), "torch": torch.__version__, "threads": 1,
        "instance": {"candidates": CANDIDATES, "K": KS, "V": 1.0},
        "torchoed": {
            "weights": w_t.tolist(), "ratio_bound": res["ratio_bound"],
            "worst_efficiency_lower": res["worst_efficiency_lower"], "reason": res["reason"],
            "iterations": res["iterations"], "R_w_T_dense_det": r_w_t,
            "scenario_efficiencies_dense_det": effs_t, "fresh_cert_ratio_bound_with_lam": cert_lam,
            "g2_target_ge_1_minus_1e6": "PASS" if res["ratio_bound"] >= 1.0 - 1e-6 else "FAIL",
        },
        "icaod": {
            "status": "NOT_RUN", "R_w_R_dense_det": "NOT_RUN", "maximin_certificate_w_R": "NOT_RUN",
            "attempts": [
                {"file": "reports/w23-icaod-minimax-mm/r.json", "status": r912["status"], "error": r912["error"]},
                {"file": "reports/w23-icaod-localdes-probe/probe.json", "status": p941["minimax"]["status"], "error": p941["minimax"]["error"]},
                {"file": "reports/w23-icaod-minimax-free/probe.json", "status": "NOT_RUN", "free": p957["free"]},
            ],
            "locally_crosscheck": {"max_abs_dx": dx, "max_abs_dw": dw},
        },
        "match_verdict": "NOT_RUN",
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
