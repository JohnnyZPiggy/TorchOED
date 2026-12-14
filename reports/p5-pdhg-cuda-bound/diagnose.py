"""Compare the production PDHG loop and certificates on CPU and CUDA."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

CONTENT = Path("/content")
OUTPUT = CONTENT / "g1-crossover.json"
SOURCE = "aff5c0501fb4921bc97e13e9b51f266c7494ab0a"


def save(data):
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    for dest, raw in ((OUTPUT, payload), (OUTPUT.with_suffix(".sha256"),
                                         hashlib.sha256(payload).hexdigest().encode())):
        temp = dest.with_name(dest.name + ".tmp")
        temp.write_bytes(raw)
        temp.replace(dest)


def summarize(F, w, S, eye, library_bounds):
    M = F.mT @ (w[:, None] * F)
    s_eigs = torch.linalg.eigvalsh(S)
    m_eigs = torch.linalg.eigvalsh(M)
    sign, logabsdet = torch.linalg.slogdet(S)
    value, primal, dual = library_bounds(F, "D", w, S, eye)
    return dict(sum_error=float(w.sum()) - 1., weight_min=float(w.min()), negative_count=int((w < 0).sum()),
                value=float(value), primal=float(primal), dual=float(dual),
                max_s=float(((F @ S) * F).sum(-1).max()), sign=float(sign), logabsdet=float(logabsdet),
                S_eigen_min=float(s_eigs[0]), S_eigen_max=float(s_eigs[-1]),
                M_eigen_min=float(m_eigs[0]), M_eigen_max=float(m_eigs[-1]))


def trace(F, data, device, size, seed, published):
    from torchoed.solvers.pdhg import _T0, _pdhg_bounds, _pdhg_linesearch_step

    w = F.new_full((len(F),), 1 / len(F))
    eye = torch.eye(F.shape[1], dtype=F.dtype, device=F.device)
    S = torch.cholesky_inverse(torch.linalg.cholesky(F.mT @ (w[:, None] * F)))
    average = torch.zeros_like(w)
    t, theta, step_sum = _T0, 1., 0.
    initial = summarize(F, w, S, eye, _pdhg_bounds)
    best_bound = max(initial["primal"], initial["dual"])
    result = dict(device=device, size=size, seed=seed, published=published, trace=[])
    data["runs"].append(result)
    result["trace"].append(dict(k=0, t=t, theta=theta, current=initial,
                                best_bound=best_bound, selected="current"))
    save(data)
    for k in range(1, 6):
        w, S, t, theta = _pdhg_linesearch_step(F, "D", w, S, t, theta)
        step_sum += t
        average += (t / step_sum) * (w - average)
        _, primal, dual = _pdhg_bounds(F, "D", torch.stack((w, average)), S, eye)
        batched = torch.maximum(primal, dual)
        candidates = torch.cat((F.new_tensor([best_bound]), batched))
        best_bound, index = candidates.max(0)
        best_bound = float(best_bound)
        result["trace"].append(dict(
            k=k, t=t, theta=theta, current=summarize(F, w, S, eye, _pdhg_bounds),
            average=summarize(F, average, S, eye, _pdhg_bounds),
            batched_primal=primal.tolist(), batched_dual=dual.tolist(),
            best_bound=best_bound, selected=("previous best", "current", "average")[int(index)]))
        save(data)


@torch.no_grad()
def main():
    data = dict(status="RUNNING", library_sha=SOURCE, driver_sha=os.environ["SAE_CANDIDATE_SHA"],
                device_observed=json.loads(os.environ["SAE_DEVICE_OBSERVED"]),
                torch=torch.__version__, cuda=torch.version.cuda, runs=[])
    save(data)
    root = CONTENT / "pdhg-1746-source"
    try:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/JohnnyZPiggy/TorchOED.git", str(root)], check=True, timeout=100)
        subprocess.run(["git", "-C", str(root), "checkout", "--detach", SOURCE], check=True, timeout=60)
        sys.path.insert(0, str(root / "src"))
        from torchoed import approximate_design

        cases = [(1_000_000, 1703), (100_000, 1703), (100_000, 1704), (100_000, 1705),
                 (100_000, 1706), (10_000_000, 1703)]
        for size, seed in cases:
            free, _ = torch.cuda.mem_get_info()
            if size == 10_000_000 and free < 10 * 2**30:
                data["large_case"] = "NOT_RUN: less than 10 GiB device memory free"
                break
            generator = torch.Generator().manual_seed(seed)
            features = torch.randn(size, 10, dtype=torch.float64, generator=generator)
            reproduced = False
            for device in ("cuda", "cpu"):
                F = features.to(device)
                answer = approximate_design(F, "D", method="pdhg", tol=1e-6, max_iter=2000)
                metrics = {key: float(answer[key]) for key in ("value", "efficiency_bound", "iterations")}
                metrics["weight_sum"] = float(answer["weights"].sum())
                reproduced |= device == "cuda" and metrics["efficiency_bound"] > 1.
                trace(F, data, device, size, seed, metrics)
                del F, answer
            if reproduced:
                data["reproduced"] = True
                break
        data.setdefault("reproduced", False)
        data["status"] = "PASS"
    except Exception as error:
        data.update(status="BLOCKED", error=f"{type(error).__name__}: {error}")
    save(data)


if __name__ == "__main__":
    main()
