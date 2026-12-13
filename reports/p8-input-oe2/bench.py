"""Frozen §242 second-order OE spectrum reproduction."""
import json
import math
from pathlib import Path
import platform
import time

import torch
from torchoed import input_spectrum_design

REFERENCE = 17.9466081032323225
ATOMS = torch.tensor([0.360897050710683321349477258254, 0.565996944271211739939676556779], dtype=torch.float64)


def components(omega):
    z = torch.exp(-1j * omega)
    B, F = z + 0.5 * z.square(), 1 - 1.5 * z + 0.7 * z.square()
    g = torch.stack((z / F, z.square() / F, -z * B / F.square(), -z.square() * B / F.square()), dim=-1)
    return g.real, g.imag


def information(omega, weights):
    real, imag = components(omega)
    return real.mT @ (weights[:, None] * real) + imag.mT @ (weights[:, None] * imag)


def sensitivity(omega, M):
    real, imag = components(omega)
    inverse = torch.linalg.inv(M)
    return ((real @ inverse) * real + (imag @ inverse) * imag).sum(dim=-1)


def main():
    b, f = ATOMS.new_tensor([1., .5]), ATOMS.new_tensor([-1.5, .7])
    support_grid = torch.cat((torch.linspace(0, torch.pi, 201, dtype=torch.float64), ATOMS)).sort().values
    validation_grid = torch.linspace(0, torch.pi, 1_000_000, dtype=torch.float64)
    rows = []
    for label, options in (("256", {"n_grid": 256}), ("4096", {"n_grid": 4096}), ("support", {"omegas": support_grid})):
        started = time.perf_counter()
        result = input_spectrum_design(b, f, criterion="D", tol=1e-9, max_iter=200_000, **options)
        seconds = time.perf_counter() - started
        weights, omegas = result["weights"], result["omegas"]
        M = information(omegas, weights)
        logdet = float(torch.linalg.slogdet(M).logabsdet)
        efficiency = math.exp((logdet - REFERENCE) / 4)
        top = weights.topk(2).indices
        top = top[omegas[top].argsort()]
        bound = float(result["efficiency_bound"])
        support_match = torch.equal(omegas[top], ATOMS) and bool(((weights[top] - .5).abs() <= 1e-3).all())
        match = efficiency >= 1 - (1e-6 if label == "support" else 1e-3)
        if label == "support":
            match = match and support_match
        verdict = "FAIL" if efficiency > 1 + 1e-9 or bound > efficiency + 1e-9 else ("MATCH" if match else "NO MATCH")
        row = dict(grid=label, seconds=seconds, iterations=result["iterations"], value=float(result["value"]),
                   efficiency_bound=bound, rescored_efficiency=efficiency, logdet=logdet,
                   max_sensitivity=float(sensitivity(validation_grid, M).max()),
                   top_omegas=omegas[top].tolist(), top_weights=weights[top].tolist(), verdict=verdict)
        if label == "support":
            reported = result["information"]
            scale = float((reported * M).sum() / M.square().sum())
            row.update(information_scale=scale, scale_residual=float((reported - scale * M).abs().max()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    data = dict(environment=dict(cpu=platform.processor(), python=platform.python_version(),
                                 torch=torch.__version__, threads=torch.get_num_threads()), rows=rows)
    Path(__file__).with_name("results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
