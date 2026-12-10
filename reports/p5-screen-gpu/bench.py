"""Same-host float64 CPU/CUDA benchmark for approximate_design(screen_every=10) D to m=10^7 (#1449)."""
import datetime
import hashlib
import json
import os
import pathlib
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback

import torch as t

t.set_num_threads(os.cpu_count() or 1)
ROOT = pathlib.Path('/content/torchoed1449')
SOURCE = 'ac5f01491114663fb9ce05665c78152800b4e28c'
OUT = pathlib.Path('/content/p5-screen-gpu-1449-results.json')
STARTED = time.monotonic()
ROW_CAP = 1200
SCIENCE_CAP = 4800
DEADLINE = STARTED + SCIENCE_CAP
SEEDS = (0, 1, 2)

rows = (
    [dict(m=1_000_000, seed=s, method='multiplicative', screen_every=10, device='cuda', status='NOT_RUN') for s in SEEDS]
    + [dict(m=1_000_000, seed=s, method='multiplicative', screen_every=10, device='cpu', status='NOT_RUN') for s in SEEDS]
    + [dict(m=1_000_000, seed=s, method='multiplicative', screen_every=0, device='cuda', status='NOT_RUN') for s in SEEDS]
    + [dict(m=10_000_000, seed=s, method='multiplicative', screen_every=10, device='cuda', status='NOT_RUN') for s in SEEDS]
    + [dict(m=10_000_000, seed=0, method='away', screen_every=0, device='cuda', status='NOT_RUN')]
    + [dict(m=1_000_000, seed=s, method='multiplicative', screen_every=0, device='cpu', status='NOT_RUN') for s in SEEDS]
    + [dict(m=10_000_000, seed=0, method='multiplicative', screen_every=0, device='cuda', status='NOT_RUN')]
)

cpu_model = next(
    (l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
    platform.processor(),
)
nvidia_smi = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
    text=True,
).strip()

data = dict(
    status='RUNNING',
    source_sha=SOURCE,
    driver_commit=os.environ.get('SAE_DRIVER_COMMIT', ''),
    tol=1e-6,
    p=10,
    row_cap_seconds=ROW_CAP,
    science_cap_seconds=SCIENCE_CAP,
    rows=rows,
    device_agreements=[],
    seed_summaries=[],
    environment=dict(
        python=platform.python_version(),
        torch=t.__version__,
        cuda=t.version.cuda,
        gpu_model=t.cuda.get_device_name(0),
        nvidia_smi=nvidia_smi,
        threads=t.get_num_threads(),
        cpu=cpu_model,
    ),
)

weights_1e6: dict[tuple[int, int, str], tuple[t.Tensor, float]] = {}


class RowTimeout(TimeoutError):
    pass


class ScienceTimeout(TimeoutError):
    pass


def _timeout(*_):
    if time.monotonic() >= DEADLINE:
        raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
    raise RowTimeout(f'{ROW_CAP}s row budget reached')


def _extract_partial(exc):
    tb = exc.__traceback__
    partial = {}
    while tb is not None:
        if tb.tb_frame.f_code.co_name == 'approximate_design':
            loc = tb.tb_frame.f_locals
            if 'iteration' in loc:
                partial['partial_iterations'] = int(loc['iteration'])
            if 'bound' in loc and isinstance(loc['bound'], (int, float)):
                partial['partial_efficiency_bound'] = float(loc['bound'])
            break
        tb = tb.tb_next
    return partial


def save():
    passed = {(r['m'], r['seed'], r['method'], r['screen_every'], r['device']): r for r in rows if r['status'] == 'PASS'}
    agreements = []
    for s in SEEDS:
        for se in (10, 0):
            rc = passed.get((1_000_000, s, 'multiplicative', se, 'cuda'))
            rp = passed.get((1_000_000, s, 'multiplicative', se, 'cpu'))
            wc = weights_1e6.get((s, se, 'cuda'))
            wp = weights_1e6.get((s, se, 'cpu'))
            if rc and rp and wc and wp:
                max_dw = float((wc[0] - wp[0]).abs().max().item())
                agreements.append(dict(
                    m=1_000_000,
                    seed=s,
                    screen_every=se,
                    max_abs_dw=max_dw,
                    abs_d_logdet=abs(wc[1] - wp[1]),
                    abs_efficiency_bound_diff=abs(rc['efficiency_bound'] - rp['efficiency_bound']),
                    cpu_over_cuda_speed=rp['seconds'] / max(rc['seconds'], 1e-12),
                ))
    seed_summaries = []
    for (m, method, se, dev) in [
        (1_000_000, 'multiplicative', 10, 'cuda'),
        (1_000_000, 'multiplicative', 10, 'cpu'),
        (1_000_000, 'multiplicative', 0, 'cuda'),
        (1_000_000, 'multiplicative', 0, 'cpu'),
        (10_000_000, 'multiplicative', 10, 'cuda'),
    ]:
        rs = [passed[(m, s, method, se, dev)] for s in SEEDS if (m, s, method, se, dev) in passed]
        if rs:
            secs = [r['seconds'] for r in rs]
            iters = [r['iterations'] for r in rs]
            seed_summaries.append(dict(
                m=m, method=method, screen_every=se, device=dev, n_pass=len(rs),
                median_seconds=statistics.median(secs),
                min_seconds=min(secs),
                max_seconds=max(secs),
                median_iterations=statistics.median(iters),
                min_efficiency_bound=min(r['efficiency_bound'] for r in rs),
            ))
    data['device_agreements'] = agreements
    data['seed_summaries'] = seed_summaries
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = OUT.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, OUT)
    side = OUT.with_suffix('.sha256')
    stmp = side.with_suffix('.sha256.tmp')
    stmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(stmp, side)


signal.signal(signal.SIGALRM, _timeout)
signal.setitimer(signal.ITIMER_REAL, float(SCIENCE_CAP))
current = None
done_event = threading.Event()
threading.Thread(
    target=lambda: [
        print(
            f"[keepalive] {time.monotonic() - STARTED:.0f}s cur={current and (current['m'], current['seed'], current['method'], current['screen_every'], current['device'])}",
            flush=True,
        )
        for _ in iter(lambda: done_event.wait(180), True)
    ],
    daemon=True,
).start()
save()


def run_row(m, seed, method, screen_every, device, F_dev):
    global current
    if time.monotonic() >= DEADLINE:
        raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
    current = next(
        r for r in rows
        if (r['m'], r['seed'], r['method'], r['screen_every'], r['device']) == (m, seed, method, screen_every, device)
    )
    current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    signal.setitimer(signal.ITIMER_REAL, min(float(ROW_CAP), max(1.0, DEADLINE - time.monotonic())))
    tick = time.perf_counter()
    try:
        if device == 'cuda':
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        kw = dict(method=method, tol=1e-6)
        if method == 'multiplicative':
            kw['screen_every'] = screen_every
        res = approximate_design(F_dev, 'D', **kw)
        if device == 'cuda':
            t.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        bound = float(res['efficiency_bound'])
        iters = int(res['iterations'])
        val = float(res['value'])
        w = res['weights']
        support_size = int((w > 0).sum().item())
        peak = int(t.cuda.max_memory_allocated()) if device == 'cuda' else 0
        if m == 1_000_000 and method == 'multiplicative':
            weights_1e6[(seed, screen_every, device)] = (w.detach().cpu(), val)
        current.update(
            status='PASS',
            seconds=elapsed,
            iterations=iters,
            final_active_rows='NOT_RUN',
            support_size=support_size,
            reason='converged' if bound >= 1.0 - 1e-6 else 'max_iter',
            efficiency_bound=bound,
            value=val,
            peak_gpu_bytes=peak,
        )
        print(
            f"[row] m={m} s={seed} {method} se={screen_every} {device}: "
            f"{elapsed:.3f}s it={iters} sup={support_size} val={val:.6f} eb={bound:.8f} peak={peak / 1e6:.1f}MB",
            flush=True,
        )
    except ScienceTimeout as exc:
        partial = _extract_partial(exc)
        current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error='ScienceTimeout', **partial)
        print(f"[row] m={m} s={seed} {method} se={screen_every} {device}: BLOCKED ScienceTimeout {partial}", flush=True)
        raise
    except Exception as exc:
        partial = _extract_partial(exc)
        current.update(
            status='BLOCKED',
            seconds=time.perf_counter() - tick,
            error=type(exc).__name__,
            exception=traceback.format_exc(),
            **partial,
        )
        print(f"[row] m={m} s={seed} {method} se={screen_every} {device}: BLOCKED {type(exc).__name__} {partial}: {exc}", flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, DEADLINE - time.monotonic()))
        save()


try:
    if not ROOT.exists():
        subprocess.run(
            ['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(ROOT)],
            check=True,
            timeout=120,
        )
    subprocess.run(['git', 'checkout', '--detach', '-q', SOURCE], cwd=ROOT, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sys.path.insert(0, str(ROOT / 'src'))
    from torchoed import approximate_design

    # 1. m = 10^6: fast rows first (s=10 cuda/cpu, s=0 cuda) for all 3 seeds
    for seed in SEEDS:
        F_cpu = t.randn(1_000_000, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        F_cuda = F_cpu.to('cuda')
        t.cuda.synchronize()
        run_row(1_000_000, seed, 'multiplicative', 10, 'cuda', F_cuda)
        run_row(1_000_000, seed, 'multiplicative', 10, 'cpu', F_cpu)
        run_row(1_000_000, seed, 'multiplicative', 0, 'cuda', F_cuda)
        del F_cpu, F_cuda
        t.cuda.empty_cache()

    # 2. m = 10^7: s=10 cuda (seeds 0..2), away cuda (seed 0)
    for seed in SEEDS:
        F_cpu = t.randn(10_000_000, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        F_cuda = F_cpu.to('cuda')
        del F_cpu
        t.cuda.synchronize()
        run_row(10_000_000, seed, 'multiplicative', 10, 'cuda', F_cuda)
        if seed == 0:
            run_row(10_000_000, 0, 'away', 0, 'cuda', F_cuda)
        del F_cuda
        t.cuda.empty_cache()

    # 3. Potentially slow rows: m = 10^6 s=0 cpu (seeds 0..2), then m = 10^7 s=0 cuda (seed 0, 1200s limit)
    for seed in SEEDS:
        F_cpu = t.randn(1_000_000, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        run_row(1_000_000, seed, 'multiplicative', 0, 'cpu', F_cpu)
        del F_cpu

    F_cpu = t.randn(10_000_000, 10, generator=t.Generator().manual_seed(0), dtype=t.float64)
    F_cuda = F_cpu.to('cuda')
    del F_cpu
    t.cuda.synchronize()
    run_row(10_000_000, 0, 'multiplicative', 0, 'cuda', F_cuda)
    del F_cuda
    t.cuda.empty_cache()

    data['status'] = 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'PARTIAL'
except Exception:
    data.update(status='BLOCKED', exception=traceback.format_exc())
    if current is not None and current['status'] == 'RUNNING':
        current.update(status='BLOCKED', exception=data['exception'])
finally:
    done_event.set()
    signal.setitimer(signal.ITIMER_REAL, 0)
    data['science_seconds'] = time.monotonic() - STARTED
    save()
    pathlib.Path('/content/p5-screen-gpu-1449.exit').write_text('0')
