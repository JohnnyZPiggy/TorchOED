"""Same-host A/D screening and mirror runs for #1542."""
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import torch

SOURCE = "9c5b11018bdff58c2ce4ae419eab32cefc7aa1d3"
OUT = Path("/content/1542-results.json")
ROOT = Path("/content/torchoed1542")
METHODS = ("multiplicative", "away")
GRID = (
    [(m, seed, "A", method, screen, "cuda")
     for m, seeds in ((10**6, range(3)), (10**7, (0,)))
     for seed in seeds for method in METHODS for screen in (10, 0)]
    + [(10**6, 0, c, method, 10, device)
       for c, devices in (("A", ("cpu",)), ("D", ("cuda", "cpu")))
       for method in METHODS for device in devices]
    + [(10**6, 0, c, "mirror", 0, device) for c in ("D", "A") for device in ("cuda", "cpu")]
)
KEYS = ("m", "seed", "criterion", "method", "screen_every", "device")


def main():
    torch.set_num_threads(os.cpu_count() or 1)
    rows = [dict(zip(KEYS, key), status="NOT_RUN") for key in GRID]
    data = dict(status="RUNNING", rows=rows, source_sha=SOURCE,
                driver_commit=os.environ["SAE_CANDIDATE_SHA"],
                device_observed=json.loads(os.environ["SAE_DEVICE_OBSERVED"]),
                environment=dict(python=platform.python_version(), torch=torch.__version__,
                                 cuda=torch.version.cuda, threads=torch.get_num_threads(),
                                 cpu=next(line.split(":", 1)[1].strip() for line in
                                          Path("/proc/cpuinfo").read_text().splitlines()
                                          if line.startswith("model name"))))
    deadline = time.monotonic() + 7200

    def save():
        pairs = []
        passed = {tuple(r[k] for k in KEYS): r for r in rows if r["status"] == "PASS"}
        for (m, seed, c, method, screen, device), row in passed.items():
            candidates = []
            if screen == 10 and device == "cuda":
                candidates.append(("screen", (m, seed, c, method, 0, device)))
            if device == "cuda":
                candidates.append(("device", (m, seed, c, method, screen, "cpu")))
            for kind, key in candidates:
                other = passed.get(key)
                if other is None:
                    continue
                delta = abs(row["value"] - other["value"]) / max(abs(other["value"]), 1e-300)
                bounds = min(row["efficiency_bound"], other["efficiency_bound"])
                pairs.append(dict(kind=kind, row=[m, seed, c, method, screen, device], relative_delta=delta,
                                  passed=delta <= 1e-8 and (kind == "device" or bounds >= 1 - 1e-6),
                                  speedup=other["seconds"] / row["seconds"]))
        data["comparisons"] = pairs
        raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
        for target, contents in ((OUT, raw), (OUT.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode())):
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(contents)
            os.replace(temporary, target)

    def timeout(*_):
        raise TimeoutError("7200 s science cap" if time.monotonic() >= deadline else "1200 s row cap")

    save()
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "-q",
                    "https://github.com/JohnnyZPiggy/TorchOED.git", str(ROOT)], check=True, timeout=120)
    subprocess.run(["git", "checkout", "--detach", "-q", SOURCE], cwd=ROOT, check=True, timeout=90)
    sys.path.insert(0, str(ROOT / "src"))
    from torchoed import approximate_design

    signal.signal(signal.SIGALRM, timeout)
    for row in rows:
        if time.monotonic() >= deadline:
            break
        m, seed, c, method, screen, device = (row[k] for k in KEYS)
        row["status"] = "RUNNING"
        save()
        tick = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, max(.001, min(1200, deadline - time.monotonic())))
        try:
            F = torch.randn(m, 10, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            options = dict(tol=1e-4, max_iter=20_000) if method == "mirror" else dict(tol=1e-6)
            r = approximate_design(F, c, method=method, screen_every=screen, **options)
            if device == "cuda":
                torch.cuda.synchronize()
            row.update(status="PASS", seconds=time.perf_counter()-tick, iterations=r["iterations"],
                       value=float(r["value"]), efficiency_bound=float(r["efficiency_bound"]),
                       peak_gpu_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
        except TimeoutError as exc:
            row.update(status="TIMEOUT", seconds=time.perf_counter()-tick, error=str(exc))
        except (ValueError, RuntimeError) as exc:
            row.update(status="FAIL", seconds=time.perf_counter()-tick, error=str(exc).splitlines()[0])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            save()
    data["status"] = "PASS" if all(r["status"] == "PASS" for r in rows) and all(
        p["passed"] for p in data["comparisons"]) else "BLOCKED"
    save()
    Path("/content/g1-driver.exit").write_text("0")


if __name__ == "__main__":
    main()
