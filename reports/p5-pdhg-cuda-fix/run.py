"""Repeat the frozen #1746 million-candidate case against the PDHG fix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch



TOL = 1e-6
SOURCE = "bfd5bf64597e6cecfd411ce8f832424106caced8"


def save(output, data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    for path, value in ((output, raw), (output.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode())):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(value)
        temporary.replace(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/content/g1-crossover.json"))
    args = parser.parse_args()
    checkout = args.output.resolve().parent / "pdhg-1765-library"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", "--filter=blob:none",
                    "https://github.com/JohnnyZPiggy/TorchOED.git", str(checkout)], check=True, timeout=100)
    subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", SOURCE],
                   check=True, timeout=65)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != SOURCE:
        raise RuntimeError(f"library SHA mismatch: {actual}")
    sys.path.insert(0, str(checkout / "src"))
    import torchoed
    if not Path(torchoed.__file__).resolve().is_relative_to(checkout.resolve()):
        raise RuntimeError(f"unexpected import: {torchoed.__file__}")
    print(f"TorchOED {torchoed.__file__}; library SHA {actual}", flush=True)
    size = 1000 if args.preflight else 1_000_000
    data = dict(status="RUNNING", library_sha=SOURCE, driver_sha=os.getenv("SAE_CANDIDATE_SHA", "local-preflight"),
                device_observed=json.loads(os.getenv("SAE_DEVICE_OBSERVED", "{}")),
                torch=torch.__version__, cuda=torch.version.cuda, runs={})
    save(args.output, data)
    try:
        features = torch.randn(size, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(1703))
        inputs = [("cpu", features)]
        if not args.preflight:
            inputs.insert(0, ("cuda", features.cuda()))
        for objective in ("D", "A"):
            rows = data["runs"][objective] = {}
            for device, matrix in inputs:
                start = time.perf_counter()
                result = torchoed.approximate_design(matrix, objective, method="pdhg", tol=TOL, max_iter=2000)
                if device == "cuda":
                    torch.cuda.synchronize()
                rows[device] = {key: float(result[key]) for key in ("value", "efficiency_bound", "iterations")}
                rows[device]["wall_s"] = time.perf_counter() - start
                save(args.output, data)
            if args.preflight:
                continue
            gpu, cpu = (rows[device]["efficiency_bound"] for device in ("cuda", "cpu"))
            rows["pass"] = gpu <= 1 and (abs(gpu - cpu) <= 1e-9 or min(gpu, cpu) >= 1 - TOL)
            save(args.output, data)
        data["status"] = "PASS" if args.preflight or all(rows["pass"] for rows in data["runs"].values()) else "FAIL"
    except Exception as error:
        data.update(status="BLOCKED", error=f"{type(error).__name__}: {error}")
    save(args.output, data)
    if data["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
