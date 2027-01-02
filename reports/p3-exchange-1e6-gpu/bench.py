"""Frozen #1634 exact D exchange retry: 10^6 CUDA + 10^5 CPU with 60s telemetry."""

from datetime import datetime, timezone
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
TELEMETRY = CONTENT / "telemetry.jsonl"
PREV_RESULTS = CONTENT / "prev_results.json"
REPO = CONTENT / "torchoed-1634"
SOURCE = "14a946afcf7262865283fdb55a00aa0dc5e96aad"
PATHS = ((1_000_000, "cuda"), (100_000, "cpu"))
TELEMETRY_INTERVAL_S = 60.0
SCIENCE_BUDGET_S = 6950.0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save(data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    for dest, payload in ((OUTPUT, raw), (OUTPUT.with_suffix(".sha256"), hashlib.sha256(raw).hexdigest().encode())):
        temp = dest.with_name(dest.name + ".tmp")
        temp.write_bytes(payload)
        temp.replace(dest)


def append_telemetry(sample):
    with TELEMETRY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(sample, allow_nan=False) + "\n")
        fh.flush()


def probe_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version",
             "--format=csv,noheader,nounits"], text=True, timeout=10,
        ).strip()
        rows = []
        for line in out.splitlines():
            name, used, total, util, drv = [p.strip() for p in line.split(",")]
            rows.append(dict(name=name, memory_used_mib=int(used), memory_total_mib=int(total),
                             utilization_pct=int(util), driver_version=drv))
        return rows
    except Exception as exc:
        return [dict(error=str(exc))]


def probe_proc_and_mem(pid):
    rss_kib = hwm_kib = mem_avail_kib = mem_total_kib = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kib = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kib = int(line.split()[1])
    except FileNotFoundError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                mem_avail_kib = int(line.split()[1])
            elif line.startswith("MemTotal:"):
                mem_total_kib = int(line.split()[1])
    except FileNotFoundError:
        pass
    return rss_kib, hwm_kib, mem_avail_kib, mem_total_kib


def probe_device():
    if "SAE_DEVICE_OBSERVED" in os.environ:
        return json.loads(os.environ["SAE_DEVICE_OBSERVED"])
    import torch

    gpu = probe_gpu()
    info = dict(status="AVAILABLE" if torch.cuda.is_available() else "UNAVAILABLE",
                version=torch.__version__, cuda=torch.version.cuda)
    if torch.cuda.is_available():
        info.update(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)))
    return dict(nvidia_smi=gpu, torch=info)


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


def run_row(m, device, deadline, data, row):
    spool = CONTENT / f"row-{m}-{device}.log"
    peak_kib = 0
    row_start = time.monotonic()
    next_log = row_start
    last_sample = None
    with spool.open("w") as log:
        proc = subprocess.Popen([sys.executable, "-u", __file__, str(m), device],
                                stdout=log, stderr=subprocess.STDOUT)
        print(f"row {device} m={m} pid={proc.pid}", flush=True)
        while proc.poll() is None:
            now = time.monotonic()
            rss_kib, hwm_kib, mem_avail_kib, mem_total_kib = probe_proc_and_mem(proc.pid)
            peak_kib = max(peak_kib, rss_kib or 0, hwm_kib or 0)
            if now >= next_log:
                last_sample = dict(utc=utc_now(), elapsed_s=round(now - row_start, 2), m=m, device=device,
                                   pid=proc.pid, status="running", exit_code=None, rss_kib=rss_kib,
                                   hwm_kib=hwm_kib, peak_rss_kib=peak_kib, mem_avail_kib=mem_avail_kib,
                                   mem_total_kib=mem_total_kib, gpu=probe_gpu())
                append_telemetry(last_sample)
                row["last_telemetry"] = last_sample
                save(data)
                next_log = now + TELEMETRY_INTERVAL_S
            if now >= deadline:
                proc.kill()
                proc.wait(timeout=10)
                exit_sample = dict(utc=utc_now(), elapsed_s=round(time.monotonic() - row_start, 2), m=m,
                                   device=device, pid=proc.pid, status="timeout_killed",
                                   exit_code=proc.returncode, peak_rss_kib=peak_kib, gpu=probe_gpu())
                append_telemetry(exit_sample)
                return dict(status="BLOCKED", reason="remaining science time expired",
                            worker_exit=proc.returncode, peak_rss_kib=peak_kib, last_telemetry=exit_sample)
            time.sleep(2)
    exit_sample = dict(utc=utc_now(), elapsed_s=round(time.monotonic() - row_start, 2), m=m, device=device,
                       pid=proc.pid, status="exited", exit_code=proc.returncode, peak_rss_kib=peak_kib,
                       gpu=probe_gpu())
    append_telemetry(exit_sample)
    diagnostics = spool.read_text(errors="replace").splitlines()
    print("\n".join(diagnostics[-200:]), flush=True)
    if proc.returncode:
        return dict(status="BLOCKED", worker_exit=proc.returncode, peak_rss_kib=peak_kib,
                    last_telemetry=exit_sample, last_log_lines=diagnostics[-200:])
    out = json.loads(diagnostics[-1])
    out.update(peak_rss_kib=max(peak_kib, out["peak_rss_kib"]), worker_exit=proc.returncode,
               last_telemetry=exit_sample)
    return out


def main():
    started = time.monotonic()
    prev_rows = []
    if PREV_RESULTS.exists():
        prev = json.loads(PREV_RESULTS.read_text(encoding="utf-8"))
        for r in prev.get("rows", []):
            if r.get("status") == "PASS" and (r.get("m"), r.get("path")) in ((100_000, "cuda"), (300_000, "cuda")):
                prev_rows.append(dict(r, accepted_from="2026-12-14-t4-run"))
    device_observed = probe_device()
    data = dict(status="RUNNING", started_utc=utc_now(), source_sha=SOURCE,
                adapter_sha=os.environ.get("SAE_CANDIDATE_SHA", "unassigned"),
                rows=list(prev_rows), comparisons=[], device_observed=device_observed,
                environment=dict(python=platform.python_version(), threads=os.cpu_count(),
                                 cpu=next(line.split(":", 1)[1].strip() for line in
                                          Path("/proc/cpuinfo").read_text().splitlines()
                                          if line.startswith("model name"))))
    data["environment"].update(torch=device_observed["torch"]["version"], cuda=device_observed["torch"]["cuda"])
    save(data)
    try:
        if not REPO.exists():
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "-q",
                            "https://github.com/JohnnyZPiggy/TorchOED.git", str(REPO)], check=True, timeout=120)
        subprocess.run(["git", "checkout", "--detach", "-q", SOURCE], cwd=REPO, check=True, timeout=90)
        data["checkout_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        for m, device in PATHS:
            row = dict(case="U", m=m, criterion="D", path=device, status="RUNNING")
            data["rows"].append(row)
            save(data)
            if time.monotonic() < started + SCIENCE_BUDGET_S:
                row.update(run_row(m, device, started + SCIENCE_BUDGET_S, data, row))
            else:
                row.update(status="NOT_RUN", reason="remaining science time expired")
            save(data)
        gpu100 = next((r for r in data["rows"] if r.get("m") == 100_000 and r.get("path") == "cuda"), None)
        cpu100 = next((r for r in data["rows"] if r.get("m") == 100_000 and r.get("path") == "cpu"), None)
        if gpu100 and cpu100 and gpu100.get("status") == cpu100.get("status") == "PASS":
            difference = cpu100["shared_cpu_score"] - gpu100["shared_cpu_score"]
            match = cpu100["ids"] == gpu100["ids"] and abs(difference) <= 1e-10 * abs(cpu100["shared_cpu_score"])
            data["comparisons"].append(dict(case="U", m=100_000, criterion="D",
                                            ids_equal=cpu100["ids"] == gpu100["ids"],
                                            ids_multiset_equal=sorted(cpu100["ids"]) == sorted(gpu100["ids"]),
                                            objective_difference=difference, status="PASS" if match else "FAIL",
                                            timing_comparable=False,
                                            note="100k CUDA from accepted 2026-12-14 T4 run; 100k CPU from 2026-12-15 retry"))
        data["status"] = "PASS" if (all(r.get("status") == "PASS" and r.get("returned_vs_shared_pass")
                                        for r in data["rows"]) and data["comparisons"]
                                     and data["comparisons"][0]["status"] == "PASS") else "BLOCKED"
    except Exception:
        data.update(status="BLOCKED", error=traceback.format_exc())
    data["finished_utc"] = utc_now()
    data["science_seconds"] = time.monotonic() - started
    save(data)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        row = measured_row(int(sys.argv[1]), sys.argv[2])
        row["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(row, allow_nan=False))
    else:
        main()
