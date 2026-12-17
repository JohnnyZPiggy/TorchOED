"""Frozen solver-level S1 benchmark cases (Issue #2086)."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import sys

import torch

FROZEN = "2026-12-17"
D = torch.float64

APPROX_CASES = [
    ("S1-A1", 10_000, 10, 261001),
    ("S1-A2", 100_000, 10, 261002),
    ("S1-A3", 1_000_000, 10, 261003),
]

MAXIMIN_CASES = [
    ("S1-M1", 100_001, 60, 2),
    ("S1-M2", 1_000_001, 60, 2),
]


def digest(tensor: torch.Tensor) -> str:
    if sys.byteorder != "little":
        raise RuntimeError("Frozen input digests require a little-endian CPU")
    t = tensor.contiguous()
    assert t.dtype == D and t.device.type == "cpu"
    sha = hashlib.sha256()
    for offset in range(0, t.nbytes, 8 * 1024 * 1024):
        size = min(8 * 1024 * 1024, t.nbytes - offset)
        sha.update(ctypes.string_at(t.data_ptr() + offset, size))
    return sha.hexdigest()


def _exp_decay_F(m: int, K: int = 60) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, m, dtype=D)
    b = torch.linspace(1.0, 5.0, K, dtype=D)[:, None]
    e = torch.exp(-b * x[None, :])
    return torch.stack((e, -x[None, :] * e), dim=-1)


def load_case(case_id: str) -> torch.Tensor:
    for cid, m, p, seed in APPROX_CASES:
        if cid == case_id:
            g = torch.Generator().manual_seed(seed)
            return torch.randn((m, p), generator=g, dtype=D)
    for cid, m, K, _p in MAXIMIN_CASES:
        if cid == case_id:
            return _exp_decay_F(m, K=K)
    raise ValueError(f"Unknown S1 case: {case_id}")


def all_cases() -> list[dict]:
    out = []
    for cid, m, p, seed in APPROX_CASES:
        F = load_case(cid)
        out.append({
            "id": cid, "kind": "approximate", "shape": list(F.shape),
            "seed": seed, "sha256": digest(F),
        })
    for cid, m, K, p in MAXIMIN_CASES:
        F = load_case(cid)
        out.append({
            "id": cid, "kind": "maximin", "shape": list(F.shape),
            "seed": None, "sha256": digest(F),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen S1 solver benchmark cases.")
    parser.add_argument("--check", action="store_true", help="Print SHA-256 digests of frozen cases.")
    args = parser.parse_args()
    if args.check:
        for rec in all_cases():
            print(f"{rec['id']} shape={tuple(rec['shape'])} seed={rec['seed']} sha256={rec['sha256']}")


if __name__ == "__main__":
    main()
