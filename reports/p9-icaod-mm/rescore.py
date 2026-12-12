"""Independently rescore the two recorded ICAOD designs with Cauchy–Binet."""
import json
import math
from pathlib import Path
import sys

import torch

source = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for name, reference in (("1_10", .977990429626227), ("0.1_1", .839248108154533)):
    result = source["cases"][name]
    assert result["status"] == "PASS"
    a, b = result["k_lo"], result["k_hi"]
    k = torch.logspace(math.log10(a), math.log10(b), 100_000, dtype=torch.float64)
    k = torch.cat((k, k.new_tensor([a, b])))
    x, w = (k.new_tensor(result[key]) for key in ("x", "w"))
    i, j = torch.triu_indices(x.numel(), x.numel(), 1)
    u, v = x[i], x[j]
    z = k[:, None]
    cross = u * v * (v - u) / ((z + u) * (z + v)).square()
    determinant = cross.square() @ (w[i] * w[j])
    local = k / (2 * k + 1)
    normalizer = (.5 * local * (1 - local) / ((k + local) * (k + 1)).square()).square()
    efficiency = (determinant / normalizer).sqrt()
    idx = efficiency.argmin()
    value = float(efficiency[idx])
    verdict = "FAIL (reference)" if value > reference + 1e-9 else "MATCH" if value >= reference - 1e-3 else "NO MATCH"
    result.update(reference=reference, continuum_efficiency=value, minimizing_K=float(k[idx]), rescore_verdict=verdict)
print(json.dumps(source, indent=2))
