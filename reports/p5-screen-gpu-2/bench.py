"""Same-host float64 CPU/CUDA benchmark for screened multiplicative & away D to m=10^7 (#1483)."""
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
ROOT = pathlib.Path('/content/torchoed1483')
SOURCE = '6f52080a733f242dd22a11dd569ba1c2137a26d1'
OUT = pathlib.Path('/content/p5-screen-gpu-2-1483-results.json')
STARTED = time.monotonic()
ROW_CAP = 1200
SCIENCE_CAP = 5400
DEADLINE = STARTED + SCIENCE_CAP
SEEDS = (0, 1, 2)

rows = (
    [dict(m=1_000_000, seed=s, method=meth, screen_every=se, device='cuda', status='NOT_RUN')
     for s in SEEDS for meth in ('multiplicative', 'away') for se in (10, 0)]
    + [dict(m=1_000_000, seed=0, method=meth, screen_every=10, device='cpu', status='NOT_RUN')
       for meth in ('multiplicative', 'away')]
    + [dict(m=10_000_000, seed=0, method='multiplicative', screen_every=10, device='cuda', status='NOT_RUN'),
       dict(m=10_000_000, seed=0, method='away', screen_every=10, device='cuda', status='NOT_RUN'),
       dict(m=10_000_000, seed=0, method='away', screen_every=0, device='cuda', status='NOT_RUN'),
       dict(m=10_000_000, seed=0, method='multiplicative', screen_every=0, device='cuda', status='NOT_RUN')]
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
    screen_agreements=[],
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

weights_store: dict[tuple[int, int, str, int, str], tuple[t.Tensor, float]] = {}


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
        if tb.tb_frame.f_code.co_name in ('approximate_design', '_multiplicative_design'):
            loc = tb.tb_frame.f_locals
            if 'iteration' in loc:
                partial['partial_iterations'] = int(loc['iteration'])
            elif 'k' in loc and isinstance(loc['k'], int):
                partial['partial_iterations'] = int(loc['k'])
            if 'bound' in loc and isinstance(loc['bound'], (int, float)):
                partial['partial_efficiency_bound'] = float(loc['bound'])
            elif 'beta' in loc and isinstance(loc['beta'], (int, float)):
                partial['partial_efficiency_bound'] = float(loc['beta'])
            break
        tb = tb.tb_next
    return partial


def save():
    passed = {(r['m'], r['seed'], r['method'], r['screen_every'], r['device']): r for r in rows if r['status'] == 'PASS'}
    screen_ag = []
    for m, seeds in [(1_000_000, SEEDS), (10_000_000, (0,))]:
        for s in seeds:
            for meth in ('multiplicative', 'away'):
                r10 = passed.get((m, s, meth, 10, 'cuda'))
                r0 = passed.get((m, s, meth, 0, 'cuda'))
                if r10 and r0:
                    w10 = weights_store.get((m, s, meth, 10, 'cuda'))
                    w0 = weights_store.get((m, s, meth, 0, 'cuda'))
                    max_dw = float((w10[0] - w0[0]).abs().max().item()) if (w10 and w0) else None
                    dv = abs(r10['value'] - r0['value'])
                    screen_ag.append(dict(
                        m=m, seed=s, method=meth, device='cuda',
                        max_abs_dw=max_dw,
                        abs_d_value=dv,
                        speedup_s10_over_s0=r0['seconds'] / max(r10['seconds'], 1e-12),
                        pass_criterion=bool(dv <= 1e-8 and r10['efficiency_bound'] >= 1.0 - 1e-6 and r0['efficiency_bound'] >= 1.0 - 1e-6),
                    ))
    dev_ag = []
    for meth in ('multiplicative', 'away'):
        rc = passed.get((1_000_000, 0, meth, 10, 'cuda'))
        rp = passed.get((1_000_000, 0, meth, 10, 'cpu'))
        wc = weights_store.get((1_000_000, 0, meth, 10, 'cuda'))
        wp = weights_store.get((1_000_000, 0, meth, 10, 'cpu'))
        if rc and rp and wc and wp:
            dev_ag.append(dict(
                m=1_000_000, seed=0, method=meth, screen_every=10,
                max_abs_dw=float((wc[0] - wp[0]).abs().max().item()),
                abs_d_value=abs(wc[1] - wp[1]),
                cpu_over_cuda_speed=rp['seconds'] / max(rc['seconds'], 1e-12),
            ))
    seed_summaries = []
    for meth in ('multiplicative', 'away'):
        for se in (10, 0):
            rs = [passed[(1_000_000, s, meth, se, 'cuda')] for s in SEEDS if (1_000_000, s, meth, se, 'cuda') in passed]
            if rs:
                secs = [r['seconds'] for r in rs]
                iters = [r['iterations'] for r in rs]
                seed_summaries.append(dict(
                    m=1_000_000, method=meth, screen_every=se, device='cuda', n_pass=len(rs),
                    median_seconds=statistics.median(secs),
                    min_seconds=min(secs),
                    max_seconds=max(secs),
                    median_iterations=statistics.median(iters),
                    min_efficiency_bound=min(r['efficiency_bound'] for r in rs),
                ))
    data['screen_agreements'] = screen_ag
    data['device_agreements'] = dev_ag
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
        res = approximate_design(F_dev, 'D', method=method, tol=1e-6, screen_every=screen_every)
        if device == 'cuda':
            t.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        bound = float(res['efficiency_bound'])
        iters = int(res['iterations'])
        val = float(res['value'])
        w = res['weights']
        support_size = int((w > 0).sum().item())
        final_active = support_size if method == 'multiplicative' else 'NOT_EXPOSED'
        peak = int(t.cuda.max_memory_allocated()) if device == 'cuda' else 0
        weights_store[(m, seed, method, screen_every, device)] = (w.detach().cpu(), val)
        current.update(
            status='PASS' if bound >= 1.0 - 1e-6 else 'FAIL_TOL',
            seconds=elapsed,
            iterations=iters,
            final_active_rows=final_active,
            support_size=support_size,
            reason='converged' if bound >= 1.0 - 1e-6 else 'max_iter',
            efficiency_bound=bound,
            value=val,
            peak_gpu_bytes=peak,
        )
        print(
            f"[row] m={m} s={seed} {method} se={screen_every} {device}: "
            f"{elapsed:.3f}s it={iters} act={final_active} sup={support_size} val={val:.8f} eb={bound:.8f} peak={peak / 1e6:.1f}MB",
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

    # 1. m = 10^6: seeds 0..2 CUDA (multiplicative & away, se in {10, 0}) + seed 0 CPU (se=10)
    for seed in SEEDS:
        F_cpu = t.randn(1_000_000, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        F_cuda = F_cpu.to('cuda')
        t.cuda.synchronize()
        for meth in ('multiplicative', 'away'):
            run_row(1_000_000, seed, meth, 10, 'cuda', F_cuda)
            run_row(1_000_000, seed, meth, 0, 'cuda', F_cuda)
            if seed == 0:
                run_row(1_000_000, 0, meth, 10, 'cpu', F_cpu)
        del F_cpu, F_cuda
        t.cuda.empty_cache()

    # 2. m = 10^7: seed 0 CUDA (screened first, then unscreened away, then unscreened multiplicative)
    F_cpu = t.randn(10_000_000, 10, generator=t.Generator().manual_seed(0), dtype=t.float64)
    F_cuda = F_cpu.to('cuda')
    del F_cpu
    t.cuda.synchronize()
    run_row(10_000_000, 0, 'multiplicative', 10, 'cuda', F_cuda)
    run_row(10_000_000, 0, 'away', 10, 'cuda', F_cuda)
    run_row(10_000_000, 0, 'away', 0, 'cuda', F_cuda)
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
    pathlib.Path('/content/p5-screen-gpu-2-1483.exit').write_text('0')
