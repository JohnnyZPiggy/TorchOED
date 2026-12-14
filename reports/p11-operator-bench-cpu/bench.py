"""Measure the 16 frozen W75 CPU operator cases in separate processes."""

import importlib.util
import json
import os
import platform
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parent
BASE = "aff5c0501fb4921bc97e13e9b51f266c7494ab0a"
spec = importlib.util.spec_from_file_location("frozen", ROOT / "benchmarks/p11/cases.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


def timed(fn):
    fn()
    periods = []
    for _ in range(5):
        start = time.perf_counter()
        output = fn()
        periods.append(time.perf_counter() - start)
    return output, {"median_s": statistics.median(periods), "min_s": min(periods)}


def run_case(number, threads):
    from torchoed.operators.information import _gram, _gram_float32
    from torchoed.operators.low_rank import _d_rank_update
    from torchoed.operators.projections import _project_simplex
    from torchoed.operators.spectral import _cholesky_logdet

    torch.set_num_threads(1)
    manifest = json.loads((frozen.ROOT / "cases.json").read_text())
    case = manifest["cases"][number - 1]
    source = {}
    generator = torch.Generator().manual_seed(case["seed"])
    dtype = torch.float64
    if number <= 8 or number >= 15:
        index = number - 1 if number <= 4 else number - 5 if number <= 8 else (0, 2)[number - 15]
        m, p = frozen.SHAPES[index]
        F, w = frozen.inputs(m, p, case["seed"])
        source.update(F=F, w=w)
        if number >= 15:
            source["alpha"] = torch.full((10_000,), 1 / m, dtype=dtype)
    elif number <= 10:
        p = (10, 50)[number - 9]
        source["G"] = torch.randn((1024, p, p), generator=generator, dtype=dtype)
    elif number <= 12:
        source["a"] = 3 * torch.randn((1_000_000, 10_000_000)[number - 11],
                                      generator=generator, dtype=dtype)
    else:
        source["scores"] = torch.randn(10_000_000, generator=generator, dtype=dtype)
    hashed = [source[k] for k in case.get("hashed_inputs", case["inputs"])]
    if case["hash_scope"] != "all elements":
        hashed = [tensor[:1_000_000] for tensor in hashed]
    if frozen.digest(hashed) != case["sha256"]:
        raise ValueError("frozen raw data hash mismatch")
    torch.set_num_threads(threads)
    rss_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    fp32 = None
    if number <= 4:
        result, info = timed(lambda: _gram(F, w))
        reference = F.mT @ (w[:, None] * F)
        error = float((result - reference).norm() / reference.norm())
        passed = error <= 1e-12
        (approximation, coefficient), mixed = timed(lambda: _gram_float32(F, w))
        rounded, weights = F.float().double(), w.float().double()
        lift = rounded.mT @ (weights[:, None] * rounded)
        bound = coefficient * (rounded.abs().mT @ (weights[:, None] * rounded.abs()))
        absolute = (approximation - lift).abs()
        fp32 = dict(**mixed, ratio=info["median_s"]/mixed["median_s"],
                    max_abs=float(absolute.max()), certified=bool((absolute <= bound).all()))
    elif number <= 8:
        M = F.mT @ (w[:, None] * F)
        def sensitivities():
            L = torch.linalg.cholesky(M)
            d = (F * torch.cholesky_solve(F.mT, L).mT).sum(-1)
            return d, d.max()
        (d, maximum), info = timed(sensitivities)
        reference = (F * torch.linalg.solve(M, F.mT).mT).sum(-1)
        error = max(float((d - reference).abs().max()), float((maximum - reference.max()).abs()))
        passed = torch.allclose(d, reference, rtol=1e-12, atol=1e-12)
        passed &= torch.isclose(maximum, reference.max(), rtol=1e-12, atol=1e-12).item()
    elif number <= 10:
        G = source["G"]
        M = G @ G.mT / p + torch.eye(p, dtype=dtype)
        result, info = timed(lambda: _cholesky_logdet(torch.linalg.cholesky(M)))
        reference = torch.linalg.slogdet(M).logabsdet
        error = float((result - reference).abs().max())
        passed = torch.allclose(result, reference, rtol=1e-12, atol=1e-12)
    elif number <= 12:
        a = source["a"]
        result, info = timed(lambda: _project_simplex(a))
        values = a.sort(descending=True).values
        ranks = torch.arange(1, a.numel()+1, dtype=dtype)
        excess = (values.cumsum(0) - 1) / ranks
        selected = (values > excess).sum()
        reference = (a - excess[selected-1]).clamp_min(0)
        error = float((result - reference).abs().max())
        passed = error <= 1e-12 and float(result.min()) >= 0 and abs(float(result.sum()) - 1) <= 1e-12
    elif number <= 14:
        scores = source["scores"]
        k = (100, 10_000)[number - 13]
        (values, indices), info = timed(lambda: torch.topk(scores, k, sorted=True))
        reference, order = scores.sort(descending=True)
        error = float((values - reference[:k]).abs().max())
        passed = error == 0 and torch.equal(indices, order[:k])
    else:
        M = F.mT @ (w[:, None] * F)
        rows, alpha = F[:10_000], source["alpha"]
        features = torch.zeros((2, p), dtype=dtype)
        def update():
            H = torch.linalg.inv(M)
            history = []
            for row, amount in zip(rows, alpha):
                features[0] = row
                H, _ = _d_rank_update(features, H, features.new_zeros(2), 0, 1, amount)
                history.append(H)
            return torch.stack(history)
        inverse, info = timed(update)
        increments = alpha[:, None, None] * (rows[:, :, None] * rows[:, None, :])
        reference = torch.linalg.inv(M + increments.cumsum(0))
        error = float(((inverse - reference).norm(dim=(1, 2)) / reference.norm(dim=(1, 2))).max())
        passed = error <= 1e-10
    return dict(id=case["id"], operator=case["operator"], inputs=case["inputs"], hash="PASS",
                accuracy="PASS" if passed else "FAIL", max_error=error, **info,
                peak_mib=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-rss_start)/1024,
                float32=fp32)


def main():
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    cpus = os.cpu_count()
    threads = min(8, cpus)
    data = dict(cpu=model, threads=threads, logical_cpus=cpus, os=platform.platform(),
                python=platform.python_version(), torch=torch.__version__, main_sha=BASE, rows=[])
    start = time.monotonic()
    for number in range(1, 17):
        budget = min(180, 1780 - (time.monotonic() - start))
        try:
            if budget <= 0:
                raise subprocess.TimeoutExpired("", 0)
            raw = subprocess.check_output([sys.executable, __file__, str(number), str(threads)],
                                          text=True, stderr=subprocess.PIPE, timeout=budget)
            row = json.loads(raw)
        except subprocess.TimeoutExpired:
            row = dict(id=f"P11-C{number}", accuracy="NOT_RUN", reason=f"{budget:.1f} s wall limit")
        except subprocess.CalledProcessError as error:
            row = dict(id=f"P11-C{number}", accuracy="FAIL",
                       reason=error.stderr.strip().splitlines()[-1] if error.stderr else str(error))
        data["rows"].append(row)
        data["wall_s"] = time.monotonic() - start
        (REPORT / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(row["id"], row["accuracy"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(run_case(int(sys.argv[1]), int(sys.argv[2]))))
    else:
        main()
