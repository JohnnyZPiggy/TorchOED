"""CPU re-scoring of R gsDesign test.type 3/4 oracle outputs with TorchOED (#1559)."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import torch

from torchoed.group_sequential import group_sequential_futility

SF_MAP = {
    "sfLDOF": ("OF", False),
    "sfLDPocock": ("P", False),
    "sfHSD": ("HSD", True),
}


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    oracle = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CPU {platform.processor()}")
    print("Conventions: gsDesign sfHSD gamma == TorchOED HSD gamma; sfLDOF == OF; sfLDPocock == P")
    for c in oracle["cases"]:
        t = torch.tensor(c["timing"], dtype=torch.float64)
        eff, eff_has_g = SF_MAP[c["sfu"]]
        fut, fut_has_g = SF_MAP[c["sfl"]]
        res = group_sequential_futility(
            t,
            float(c["alpha"]),
            float(c["beta"]),
            efficacy=eff,
            efficacy_gamma=float(c["sfupar"]) if eff_has_g else None,
            futility=fut,
            futility_gamma=float(c["sflpar"]) if fut_has_g else None,
            binding=(int(c["test.type"]) == 3),
        )
        r_up = torch.tensor(c["upper_bound"], dtype=torch.float64)
        r_lo = torch.tensor(c["lower_bound"], dtype=torch.float64)
        du = float((res["efficacy"] - r_up).abs().max().item())
        dl = float((res["futility"] - r_lo).abs().max().item())
        di = abs(float(res["inflation"]) - float(c["inflation"]))
        verdict = "MATCH" if max(du, dl, di) <= 1e-6 else "MISMATCH"
        print(
            f"Case ({c['id']}) k={c['k']} tt={c['test.type']} {c['sfu']}/{c['sfl']}({c['sflpar']}): "
            f"R_infl={float(c['inflation']):.12f}, T_infl={float(res['inflation']):.12f}, "
            f"max|du|={du:.3e}, max|dl|={dl:.3e}, |di|={di:.3e} -> {verdict}"
        )


if __name__ == "__main__":
    main()
