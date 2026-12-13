"""Generate and verify the frozen P11 input manifest."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch

FROZEN = "2026-12-13"
ROOT = Path(__file__).resolve().parent
D = torch.float64
SHAPES = [(10_000, 10), (1_000_000, 10), (1_000_000, 50), (10_000_000, 10)]
GRAM_QUALITY = "Relative Frobenius error <= 1e-12 in float64; within §246 entrywise bound in float32."


def digest(tensors):
    if sys.byteorder != "little":
        raise RuntimeError("Frozen input digests require a little-endian CPU")
    sha = hashlib.sha256()
    for tensor in tensors:
        assert tensor.is_contiguous() and tensor.dtype == D and tensor.device.type == "cpu"
        for offset in range(0, tensor.nbytes, 8 * 1024 * 1024):
            size = min(8 * 1024 * 1024, tensor.nbytes - offset)
            sha.update(ctypes.string_at(tensor.data_ptr() + offset, size))
    return sha.hexdigest()


def inputs(m, p, seed):
    generator = torch.Generator().manual_seed(seed)
    F = torch.randn((m, p), generator=generator, dtype=D)
    e = torch.empty(m, dtype=D).exponential_(generator=generator)
    return F, e / e.sum()


def recipe(m, p):
    return (
        f"F=torch.randn(({m},{p}),generator=g,dtype=D); "
        f"e=torch.empty({m},dtype=D).exponential_(generator=g); w=e/e.sum()"
    )


def record(operator, number, seed, code, reference, quality, *, raw=None, derived=None, **tensors):
    sources = tensors if raw is None else raw
    total = sum(tensor.numel() for tensor in sources.values())
    complete = total <= 200_000_000
    hashed = sources.values() if complete else (tensor[:1_000_000] for tensor in sources.values())
    return {
        "id": f"P11-C{number}", "operator": operator,
        "inputs": {name: {"shape": list(tensor.shape), "dtype": "float64"} for name, tensor in tensors.items()},
        "seed": seed, "recipe": code, "reference": reference, "equal_quality": quality,
        **({"hashed_inputs": list(sources)} if raw is not None else {}),
        **({"derived": derived} if derived else {}),
        "sha256": digest(hashed),
        "hash_scope": "all elements" if complete else "first 1,000,000 rows per tensor",
    }


def cases():
    grams, sensitivity, updates = [], [], []
    for i, (m, p) in enumerate(SHAPES):
        seed = 171400 + i
        F, w = inputs(m, p, seed)
        grams.append(record("weighted Gram", i + 1, seed, recipe(m, p),
                            "Float64 F.T @ (w[:,None] * F).", GRAM_QUALITY, F=F, w=w))
        M = F.T @ (w[:, None] * F)
        sensitivity.append(record(
            "sensitivities and maximum", i + 5, seed, recipe(m, p) + "; M=F.T@(w[:,None]*F)",
            "Float64 (F * torch.linalg.solve(M,F.T).T).sum(-1), then max.",
            "Sensitivities and maximum agree with the float64 reference to rtol=1e-12 and atol=1e-12.",
            raw={"F": F, "w": w},
            derived="M=F.T@(w[:,None]*F) (computed at run time; not hashed — BLAS order is host-dependent)",
            F=F, M=M,
        ))
        if i in (0, 2):
            rows = F[:10_000]
            alpha = torch.full((10_000,), 1 / m, dtype=D)
            updates.append(record(
                "rank-one D inverse update", 15 + len(updates), seed,
                recipe(m, p) + f"; M=F.T@(w[:,None]*F); rows=F[:10000]; alpha=torch.full((10000,),1/{m},dtype=D)",
                "Float64 inverse after each M += alpha[i] * outer(rows[i],rows[i]); §149.",
                "Relative Frobenius error <= 1e-10 at each update.",
                raw={"F": F, "w": w, "alpha": alpha},
                derived="M=F.T@(w[:,None]*F) (computed at run time; not hashed — BLAS order is host-dependent); rows=F[:10000]",
                M=M, rows=rows, alpha=alpha,
            ))
        del F, w
    yield from grams + sensitivity
    for i, p in enumerate((10, 50)):
        seed = 171410 + i
        G = torch.randn((1024, p, p), generator=torch.Generator().manual_seed(seed), dtype=D)
        M = G @ G.mT / p + torch.eye(p, dtype=D)
        yield record("batched Cholesky log determinant", 9 + i, seed,
                     f"G=torch.randn((1024,{p},{p}),generator=g,dtype=D); M=G@G.mT/{p}+torch.eye({p},dtype=D)",
                     "Float64 torch.linalg.slogdet(M).logabsdet.",
                     "Log determinants agree to rtol=1e-12 and atol=1e-12.", raw={"G": G},
                     derived="M=G@G.mT/p+I (computed at run time; not hashed — BLAS order is host-dependent)", M=M)
    for i, n in enumerate((1_000_000, 10_000_000)):
        seed = 171420 + i
        a = 3 * torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=D)
        yield record("simplex projection", 11 + i, seed, f"a=3*torch.randn({n},generator=g,dtype=D)",
                     "Float64 sort, prefix excess threshold and clamp.",
                     "Weights agree to atol=1e-12 with nonnegativity and sum within 1e-12 of 1.", a=a)
    for i, k in enumerate((100, 10_000)):
        seed = 171430 + i
        scores = torch.randn(10_000_000, generator=torch.Generator().manual_seed(seed), dtype=D)
        if scores.unique().numel() != scores.numel():
            raise ValueError("frozen top-k scores contain ties")
        yield record(f"top-k selection (k={k})", 13 + i, seed,
                     "scores=torch.randn(10000000,generator=g,dtype=D)",
                     "Descending float64 sort with unique scores.",
                     "Exact sorted indices and scores for the top k.", scores=scores)
    yield from updates


def manifest():
    cpu = platform.processor()
    if sys.platform == "linux":
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    return {"frozen": FROZEN, "torch_version": torch.__version__,
            "environment": {"system": platform.system(), "machine": platform.machine(),
                            "release": platform.release(), "cpu": cpu},
            "serialization": "float64 contiguous little-endian bytes in hashed_inputs or inputs order", "cases": list(cases())}


def readme(data):
    lines = [
        "# Frozen P11 operator inputs", "",
        "Frozen 2026-12-13; never tuned against; changes need a Scientist decision.", "",
        "Hashes cover raw generator draws only; derived matrices (M) are defined by the recipe and are not hashed, because matmul bytes depend on the CPU's BLAS path. Raw-draw hashes are defined on Linux x86-64 (Windows torch 2.15.0+cpu produced different randn bytes).",
        f"Generator: {data['environment']['system']} {data['environment']['machine']} "
        f"({data['environment']['release']}), {data['environment']['cpu']}, "
        f"CPU torch `{data['torch_version']}`, one thread, seeded per row.",
        "Each recipe uses `D=torch.float64` and `g=torch.Generator().manual_seed(seed)`.",
        "Hash input bytes are concatenated in manifest hashed_inputs order when specified, otherwise in inputs order, with contiguous little-endian float64 payloads.",
        "No tensor blobs or benchmark results are committed.", "",
        "Regenerate and verify from the repository root:", "",
        "```text", "python benchmarks/p11/cases.py", "python benchmarks/p11/cases.py --check", "```", "",
        "| ID | Operator | Inputs and shapes | Dtype | Seed | Reference | Equal quality | SHA-256 |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    for c in data["cases"]:
        shapes = ", ".join(f"{k}: {tuple(v['shape'])}" for k, v in c["inputs"].items())
        lines.append(f"| {c['id']} | {c['operator']} | {shapes} | float64 | {c['seed']} | "
                     f"{c['reference']} | {c['equal_quality']} | `{c['sha256']}` |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = manifest()
    manifest_path = ROOT / "cases.json"
    if args.check:
        stored = json.loads(manifest_path.read_bytes())
        data["torch_version"] = stored["torch_version"]
        data["environment"] = stored["environment"]
        if data != stored or readme(data) != (ROOT / "README.md").read_text(encoding="utf-8"):
            raise SystemExit("Frozen manifest or README differs")
        print(f"Verified {len(data['cases'])} frozen inputs")
    else:
        manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        (ROOT / "README.md").write_text(readme(data), encoding="utf-8", newline="\n")
