import json, math, platform, time
from pathlib import Path
import torch
from torchoed import a_optimality, d_optimality, i_optimality, weighted_information

DIR = Path(__file__).resolve().parent


def score_weights(criterion: str, feats: list[torch.Tensor], prob: list[float], w: torch.Tensor, w_unif: torch.Tensor) -> dict:
    scores = []
    for F in feats:
        M = weighted_information(F, w)
        if criterion == "D":
            scores.append(float(d_optimality(M)))
        elif criterion == "A":
            scores.append(float(-a_optimality(M)))
        else:
            scores.append(float(-i_optimality(M, weighted_information(F, w_unif))))
    mean_val = sum(p * v for p, v in zip(prob, scores))
    return {"scenario_scores": scores, "mean_objective": mean_val, "equivalent_r_cost": -mean_val if criterion == "D" else mean_val}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    inp = json.loads((DIR / "inputs.json").read_text(encoding="utf-8"))
    ref = json.loads((DIR / "r.json").read_text(encoding="utf-8"))
    rt = json.loads((DIR / "runtime.json").read_text(encoding="utf-8"))
    x = torch.tensor(inp["x"], dtype=torch.float64)
    w_unif = torch.full((len(inp["x"]),), 1.0 / len(inp["x"]), dtype=torch.float64)
    feats = []
    for a, b in inp["parset"]:
        p = torch.sigmoid(b * (x - a))
        s = torch.sqrt(p * (1.0 - p))
        feats.append(torch.stack((-b * s, (x - a) * s), dim=-1))
    criteria_out = {}
    for crit in inp["criteria"]:
        raw = ref[crit]
        if raw.get("status") != "PASS":
            criteria_out[crit] = {"status": raw.get("status", "NOT_RUN"), "raw": raw, "verdict": "NOT_RUN"}
            continue
        wr = torch.tensor(raw["weights"], dtype=torch.float64)
        r_eval = score_weights(crit, feats, inp["prob"], wr, w_unif)
        u_eval = score_weights(crit, feats, inp["prob"], w_unif, w_unif)
        w_sum, w_min = float(wr.sum()), float(wr.min())
        w_ok = bool(abs(w_sum - 1.0) <= 1e-9 and w_min >= 0.0)
        abs_diff = abs(r_eval["equivalent_r_cost"] - raw["cost"])
        rel_diff = abs_diff / max(abs(raw["cost"]), 1e-30)
        cost_ok = bool(math.isclose(r_eval["equivalent_r_cost"], raw["cost"], rel_tol=1e-10, abs_tol=1e-10))
        criteria_out[crit] = {
            "status": "PASS", "verdict": "PASS" if (w_ok and cost_ok) else "FAIL",
            "r_weights_check": {"sum": w_sum, "min": w_min, "nonnegative": bool(w_min >= 0.0), "ok": w_ok},
            "r_scored": r_eval, "uniform_scored": u_eval,
            "r_reported_cost": raw["cost"], "abs_diff": abs_diff, "rel_diff": rel_diff, "cost_match_1e_10": cost_ok, "raw": raw,
        }
    out = {
        "run_id": rt["run_id"], "r_source_sha": rt["source_sha"], "r_wall_seconds": rt["wall_seconds"],
        "R_version": rt["R_version"], "ICAOD_version": rt["packages"].get("ICAOD"),
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "cpu_model": "AMD Ryzen 7 4800H", "cpu_threads": torch.get_num_threads(),
        "rseed": inp["rseed"], "iter": inp["iter"], "criteria": criteria_out,
    }
    (DIR / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote results.json in {time.perf_counter() - t0:.6f}s")


if __name__ == "__main__":
    main()
