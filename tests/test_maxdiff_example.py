from pathlib import Path
import runpy

import torch


def _enumerated_maxdiff_info(X: torch.Tensor, beta: torch.Tensor, model: str) -> torch.Tensor:
    S, J, p = X.shape
    M = torch.zeros((p, p), dtype=torch.float64)
    for s in range(S):
        Xs = X[s]
        for b in range(J):
            for w in range(J):
                if b == w:
                    continue
                beta_req = beta.detach().clone().requires_grad_(True)
                u = Xs @ beta_req
                if model == "sequential":
                    log_p_b = torch.log_softmax(u, dim=0)[b]
                    others = [j for j in range(J) if j != b]
                    log_p_w = torch.log_softmax(-u[others], dim=0)[others.index(w)]
                    log_p = log_p_b + log_p_w
                else:
                    diffs = torch.stack([u[i] - u[j] for i in range(J) for j in range(J) if i != j])
                    idx = b * (J - 1) + (w if w < b else w - 1)
                    log_p = torch.log_softmax(diffs, dim=0)[idx]
                (score,) = torch.autograd.grad(log_p, beta_req)
                M = M + torch.exp(log_p.detach()) * torch.outer(score, score)
    return M


def test_maxdiff_choice_design_example():
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/maxdiff_choice_design.py"),
        run_name="example",
    )
    results = example["main"]()
    beta = torch.tensor([0.5, -0.5], dtype=torch.float64)
    for model in ("sequential", "paired"):
        M_enum = _enumerated_maxdiff_info(results[model]["X"], beta, model)
        expected = float(torch.linalg.det(M_enum).pow(-0.5).item())
        assert abs(results[model]["error"] - expected) <= 1e-12 * expected
    assert results["mnl_design_sequential_error"] <= results["mnl"]["error"] * (1.0 + 1e-12)
    assert all(results[m]["converged"] for m in ("mnl", "sequential", "paired"))
