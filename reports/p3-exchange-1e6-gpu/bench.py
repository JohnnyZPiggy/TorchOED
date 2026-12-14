"""Frozen #1634 exact D exchange, with one subprocess per measured row."""

import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

CONTENT = Path("/content")
OUTPUT = CONTENT / "g1-crossover.json"
REPO = CONTENT / "torchoed-1634"
SOURCE = "14a946afcf7262865283fdb55a00aa0dc5e96aad"
PATHS = ((100_000, "cuda"), (300_000, "cuda"), (1_000_000, "cuda"), (100_000, "cpu"))


def save(data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    for dest, payload in ((OUTPUT, raw), (OUTPUT.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode())):
        temp = dest.with_name(dest.name + ".tmp")
        temp.write_bytes(payload)
        temp.replace(dest)


def measured_row(m, device):
    import torch

    torch.set_num_threads(os.cpu_count())
    sys.path.insert(0, str(REPO / "src"))
    from torchoed import d_optimality, exact_information, optimal_design, polynomial_features

    generator = torch.Generator().manual_seed(0)
    coordinates = 2 * torch.rand(m, 5, dtype=torch.float64, generator=generator) - 1
    F = polynomial_features(coordinates, 2, max_elements=2**27)
    n = 42
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = optimal_design(F.to(device), n, criterion="D", generator=torch.Generator().manual_seed(0),
                            restarts=1, max_elements=2**27)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    ids = result["ids"].cpu()
    info = exact_information(F[ids], torch.arange(n), max_elements=2**27)
    score = float(d_optimality(info))
    objective = result["objective"]
    return dict(status="PASS", seconds=seconds, objective=objective,
                efficiency_floor=result["efficiency_lower_bound"], ids=ids.tolist(),
                shared_cpu_score=score, returned_vs_shared_difference=objective - score,
                returned_vs_shared_pass=abs(objective - score) <= 1e-10 * abs(score),
                peak_gpu_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)


def run_row(m, device, deadline):
    spool = CONTENT / f"row-{m}-{device}.log"
    peak_kib = 0
    with spool.open("w") as log:
        proc = subprocess.Popen([sys.executable, "-u", __file__, str(m), device],
                                stdout=log, stderr=subprocess.STDOUT)
        print(f"row {device} m={m} pid={proc.pid}", flush=True)
        while proc.poll() is None:
            try:
                info = Path(f"/proc/{proc.pid}/status").read_text()
                peak_kib = max(peak_kib, *(int(line.split()[1]) for line in info.splitlines()
                                         if line.startswith(("VmRSS:", "VmHWM:"))), 0)
            except FileNotFoundError:
                pass
            if time.monotonic() >= deadline:
                proc.kill()
                proc.wait(timeout=10)
                return dict(status="NOT_RUN", reason="remaining science time expired", peak_rss_kib=peak_kib)
            time.sleep(2)
    diagnostics = spool.read_text(errors="replace").splitlines()
    print("\n".join(diagnostics[-200:]), flush=True)
    if proc.returncode:
        return dict(status="BLOCKED", worker_exit=proc.returncode, peak_rss_kib=peak_kib,
                    last_log_lines=diagnostics[-200:])
    row = json.loads(diagnostics[-1])
    row.update(peak_rss_kib=max(peak_kib, row["peak_rss_kib"]), worker_exit=proc.returncode)
    return row


def main():
    started = time.monotonic()
    data = dict(status="RUNNING", source_sha=SOURCE, adapter_sha=os.environ["SAE_CANDIDATE_SHA"],
                rows=[], comparisons=[], device_observed=json.loads(os.environ["SAE_DEVICE_OBSERVED"]),
                environment=dict(python=platform.python_version(), threads=os.cpu_count(),
                                 cpu=next(line.split(":", 1)[1].strip() for line in
                                          Path("/proc/cpuinfo").read_text().splitlines()
                                          if line.startswith("model name"))))
    data["environment"].update(torch=data["device_observed"]["torch"]["version"],
                               cuda=data["device_observed"]["torch"]["cuda"])
    save(data)
    try:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "-q",
                        "https://github.com/JohnnyZPiggy/TorchOED.git", str(REPO)], check=True, timeout=120)
        subprocess.run(["git", "checkout", "--detach", "-q", SOURCE], cwd=REPO, check=True, timeout=90)
        data["checkout_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        for m, device in PATHS:
            row = dict(case="U", m=m, criterion="D", path=device, status="RUNNING")
            data["rows"].append(row)
            save(data)
            if time.monotonic() < started + 6950:
                row.update(run_row(m, device, started + 6950))
            else:
                row.update(status="NOT_RUN", reason="remaining science time expired")
            save(data)
        gpu, _, _, cpu = data["rows"]
        if gpu["status"] == cpu["status"] == "PASS":
            difference = cpu["shared_cpu_score"] - gpu["shared_cpu_score"]
            match = cpu["ids"] == gpu["ids"] and abs(difference) <= 1e-10 * abs(cpu["shared_cpu_score"])
            data["comparisons"].append(dict(case="U", m=100_000, criterion="D", ids_equal=cpu["ids"] == gpu["ids"],
                                            ids_multiset_equal=sorted(cpu["ids"]) == sorted(gpu["ids"]),
                                            objective_difference=difference, status="PASS" if match else "FAIL",
                                            cpu_over_cuda=cpu["seconds"] / gpu["seconds"], timing_comparable=True))
        data["status"] = "PASS" if (all(row["status"] == "PASS" and row["returned_vs_shared_pass"]
                                        for row in data["rows"]) and data["comparisons"]
                                     and data["comparisons"][0]["status"] == "PASS") else "BLOCKED"
    except Exception:
        data.update(status="BLOCKED", error=traceback.format_exc())
    data["science_seconds"] = time.monotonic() - started
    save(data)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        row = measured_row(int(sys.argv[1]), sys.argv[2])
        row["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(row, allow_nan=False))
    else:
        main()
