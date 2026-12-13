"""Run only the five unfinished #1542 rows with synchronous artifact custody."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import textwrap
import time

import bench

ORDER = (22, 24, 23, 25, 13)
TIMEOUTS = {13: 3600}
BENCH_SHA256 = "6608a9258fbdfd09520fedcb4b8a954091e87416c1b264172a82a9d2a0e6ee1b"


def frozen_row_code():
    if hashlib.sha256(Path(bench.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != BENCH_SHA256:
        raise ValueError("bench.py hash differs from the frozen benchmark")
    # The frozen driver has no standalone row function. Reuse its science block verbatim.
    source = inspect.getsource(bench.main)
    start = source.index("            F = torch.randn(")
    end = source.index("        except TimeoutError", start)
    return compile(textwrap.dedent(source[start:end]), bench.__file__, "exec")


def write_atomic(path, contents):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(contents)
    temporary.replace(path)


def archive_stage(directory, number, data, wait_seconds=240):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    stem = directory / f"remaining-{number:02d}"
    write_atomic(stem.with_suffix(".json"), raw)
    write_atomic(stem.with_suffix(".sha256"), (digest + "\n").encode())
    print(f"checkpoint {number} {digest}", flush=True)
    ack = stem.with_suffix(".ack")
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if ack.exists():
            if ack.read_text().strip() != digest:
                raise ValueError(f"checkpoint {number} acknowledgment hash mismatch")
            return
        time.sleep(1)
    raise TimeoutError(f"checkpoint {number} custody acknowledgment missing")


def run(prior, directory, execute, archive=archive_stage):
    rows = prior["rows"]
    if [tuple(row[k] for k in bench.KEYS) for row in rows] != bench.GRID:
        raise ValueError("checkpoint grid differs from the frozen grid")
    if {i for i, row in enumerate(rows) if row["status"] == "NOT_RUN"} != set(ORDER):
        raise ValueError("checkpoint does not identify the five authorized rows")
    if sum(row["status"] == "PASS" for row in rows) != 21:
        raise ValueError("checkpoint must preserve exactly 21 PASS rows")
    for number, index in enumerate(ORDER, 1):
        row = rows[index]
        if row["status"] != "NOT_RUN":
            raise ValueError(f"refusing to rerun row {index}")
        row["run"] = 3
        started = time.monotonic()
        try:
            execute(row, TIMEOUTS.get(index, 1200))
        except TimeoutError:
            row.update(status="NOT_RUN", error="time cap", seconds=time.monotonic() - started)
        except (ValueError, RuntimeError) as exc:
            row.update(status="FAIL", error=str(exc).splitlines()[0], seconds=time.monotonic() - started)
        prior.update(checkpoints=number, status="RUNNING" if number < len(ORDER) else "COMPLETE")
        archive(directory, number, prior)
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    code = frozen_row_code()
    args.directory.mkdir(parents=True, exist_ok=True)
    bench.torch.set_num_threads(os.cpu_count() or 1)
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "-q",
                    "https://github.com/JohnnyZPiggy/TorchOED.git", str(bench.ROOT)], check=True, timeout=120)
    subprocess.run(["git", "checkout", "--detach", "-q", bench.SOURCE],
                   cwd=bench.ROOT, check=True, timeout=90)
    sys.path.insert(0, str(bench.ROOT / "src"))
    from torchoed import approximate_design

    def timeout(*_):
        raise TimeoutError("row time cap")

    signal.signal(signal.SIGALRM, timeout)

    def execute(row, cap):
        scope = dict(vars(bench), approximate_design=approximate_design, row=row)
        scope.update({k if k != "criterion" else "c": row[k] for k in bench.KEYS})
        scope["screen"] = scope.pop("screen_every")
        signal.setitimer(signal.ITIMER_REAL, cap)
        try:
            exec(code, scope)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    prior = json.loads(args.prior.read_bytes())
    prior["remaining_environment"] = dict(
        gpu=bench.torch.cuda.get_device_name(0), python=platform.python_version(),
        torch=bench.torch.__version__, cuda=bench.torch.version.cuda, threads=bench.torch.get_num_threads(),
    )
    run(prior, args.directory, execute)


if __name__ == "__main__":
    main()
