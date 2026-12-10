"""Same-host float64 CPU/CUDA benchmark for approximate_design(method='away') D/A/I to m=10^7 (#1394)."""
import datetime, hashlib, json, os, pathlib, platform, signal, statistics, subprocess, sys, threading, time, traceback
import torch as t

t.set_num_threads(os.cpu_count() or 1)
root = pathlib.Path('/content/torchoed1394')
source = '86278bcf618b0f0694b4bb52ab81a4bd4ea1515b'
out = pathlib.Path('/content/p5-away-1e7-gpu-1394-results.json')
started = time.monotonic()
ROW_CAP = 1800
SCIENCE_CAP = 6000
deadline = started + SCIENCE_CAP
CRITERIA = ('D', 'A', 'I')
SEEDS = (0, 1, 2)

rows = (
    [dict(m=1_000_000, seed=s, criterion=c, method='away', device='cuda', status='NOT_RUN') for s in SEEDS for c in CRITERIA]
    + [dict(m=1_000_000, seed=0, criterion=c, method='away', device='cpu', status='NOT_RUN') for c in CRITERIA]
    + [dict(m=10_000_000, seed=s, criterion=c, method='away', device='cuda', status='NOT_RUN') for s in SEEDS for c in CRITERIA]
)
cpu_model = next(
    (l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
    platform.processor(),
)
data = dict(
    status='RUNNING',
    source_sha=source,
    driver_commit=os.environ.get('SAE_CANDIDATE_SHA', ''),
    tol=1e-6,
    max_iter=200_000,
    p=10,
    row_cap_seconds=ROW_CAP,
    science_cap_seconds=SCIENCE_CAP,
    rows=rows,
    device_observed=json.loads(os.environ.get('SAE_DEVICE_OBSERVED', '{}')),
    environment=dict(
        python=platform.python_version(),
        torch=t.__version__,
        cuda=t.version.cuda,
        threads=t.get_num_threads(),
        cpu=cpu_model,
    ),
)


class RowTimeout(TimeoutError):
    pass


class ScienceTimeout(TimeoutError):
    pass


def timeout(*_):
    if time.monotonic() >= deadline:
        raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
    raise RowTimeout(f'{ROW_CAP}s row budget reached')


def extract_partial(exc):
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
    passed = {(r['m'], r['seed'], r['criterion'], r['device']): r for r in rows if r['status'] == 'PASS'}
    dev_cmp = []
    for c in CRITERIA:
        rc = passed.get((1_000_000, 0, c, 'cuda'))
        rp = passed.get((1_000_000, 0, c, 'cpu'))
        if rc and rp:
            dev_cmp.append(dict(
                m=1_000_000, seed=0, criterion=c,
                abs_efficiency_bound_diff=abs(rc['efficiency_bound'] - rp['efficiency_bound']),
                rel_value_diff=abs(rc['value'] - rp['value']) / max(abs(rp['value']), 1e-30),
                cpu_over_cuda_speed=rp['seconds'] / max(rc['seconds'], 1e-12),
            ))
    seed_summaries = []
    for m in (1_000_000, 10_000_000):
        for c in CRITERIA:
            rs = [passed[(m, s, c, 'cuda')] for s in SEEDS if (m, s, c, 'cuda') in passed]
            if rs:
                secs = [r['seconds'] for r in rs]
                iters = [r['iterations'] for r in rs]
                seed_summaries.append(dict(
                    m=m, criterion=c, device='cuda', n_pass=len(rs),
                    median_seconds=statistics.median(secs),
                    min_seconds=min(secs),
                    max_seconds=max(secs),
                    median_iterations=statistics.median(iters),
                    min_iterations=min(iters),
                    max_iterations=max(iters),
                    min_efficiency_bound=min(r['efficiency_bound'] for r in rs),
                ))
    data['device_agreements'] = dev_cmp
    data['seed_summaries'] = seed_summaries
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = out.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, out)
    side = out.with_suffix('.sha256')
    stmp = side.with_suffix('.sha256.tmp')
    stmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(stmp, side)


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, float(SCIENCE_CAP))
current = None
done_event = threading.Event()
threading.Thread(
    target=lambda: [print(f"[keepalive] {time.monotonic()-started:.0f}s cur={current and (current['m'], current['seed'], current['criterion'], current['device'])}", flush=True)
                    for _ in iter(lambda: done_event.wait(180), True)],
    daemon=True,
).start()
save()


def run_row(m, seed, criterion, device, F_dev, B_dev):
    global current
    if time.monotonic() >= deadline:
        raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
    current = next(r for r in rows if (r['m'], r['seed'], r['criterion'], r['device']) == (m, seed, criterion, device))
    current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    signal.setitimer(signal.ITIMER_REAL, min(float(ROW_CAP), max(1.0, deadline - time.monotonic())))
    tick = time.perf_counter()
    try:
        if device == 'cuda':
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        kw = dict(method='away', tol=1e-6, max_iter=200_000)
        if criterion == 'I':
            kw['B'] = B_dev
        res = approximate_design(F_dev, criterion, **kw)
        if device == 'cuda':
            t.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        bound = float(res['efficiency_bound'])
        iters = int(res['iterations'])
        val = float(res['value'])
        peak = int(t.cuda.max_memory_allocated()) if device == 'cuda' else 0
        current.update(
            status='PASS',
            seconds=elapsed,
            iterations=iters,
            reason='converged' if bound >= 1.0 - 1e-6 else 'max_iter',
            efficiency_bound=bound,
            value=val,
            peak_gpu_bytes=peak,
        )
        print(f"[row] m={m} s={seed} {criterion} {device}: {elapsed:.3f}s it={iters} val={val:.6f} eb={bound:.8f} peak={peak/1e6:.1f}MB", flush=True)
    except ScienceTimeout as exc:
        partial = extract_partial(exc)
        current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error='ScienceTimeout', **partial)
        print(f"[row] m={m} s={seed} {criterion} {device}: BLOCKED ScienceTimeout {partial}", flush=True)
        raise
    except Exception as exc:
        partial = extract_partial(exc)
        current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error=type(exc).__name__, exception=traceback.format_exc(), **partial)
        print(f"[row] m={m} s={seed} {criterion} {device}: BLOCKED {type(exc).__name__} {partial}: {exc}", flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
        save()


try:
    if not root.exists():
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(root)], check=True, timeout=120)
    subprocess.run(['git', 'checkout', '--detach', '-q', source], cwd=root, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    sys.path.insert(0, str(root / 'src'))
    from torchoed import approximate_design

    # 1. m = 10^6: seed 0 (CUDA then CPU), then seeds 1..2 (CUDA)
    for seed in SEEDS:
        if time.monotonic() >= deadline:
            raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
        F_cpu = t.randn(1_000_000, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        F_cuda = F_cpu.to('cuda')
        B_cuda = (F_cuda.T @ F_cuda) / 1_000_000
        B_cuda = 0.5 * (B_cuda + B_cuda.T)
        t.cuda.synchronize()
        for c in CRITERIA:
            run_row(1_000_000, seed, c, 'cuda', F_cuda, B_cuda if c == 'I' else None)
        if seed == 0:
            B_cpu = B_cuda.cpu()
            for c in CRITERIA:
                run_row(1_000_000, 0, c, 'cpu', F_cpu, B_cpu if c == 'I' else None)
            del B_cpu
        del F_cpu, F_cuda, B_cuda
        t.cuda.empty_cache()

    # 2. m = 10^7: seeds 0..2 (CUDA only)
    for seed in SEEDS:
        if time.monotonic() >= deadline:
            raise ScienceTimeout(f'{SCIENCE_CAP}s science budget reached')
        F_cpu = t.randn(10_000_000, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
        F_cuda = F_cpu.to('cuda')
        del F_cpu
        B_cuda = (F_cuda.T @ F_cuda) / 10_000_000
        B_cuda = 0.5 * (B_cuda + B_cuda.T)
        t.cuda.synchronize()
        for c in CRITERIA:
            run_row(10_000_000, seed, c, 'cuda', F_cuda, B_cuda if c == 'I' else None)
        del F_cuda, B_cuda
        t.cuda.empty_cache()

    data['status'] = 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED', exception=traceback.format_exc())
    if current is not None and current['status'] == 'RUNNING':
        current.update(status='BLOCKED', exception=data['exception'])
finally:
    done_event.set()
    signal.setitimer(signal.ITIMER_REAL, 0)
    data['science_seconds'] = time.monotonic() - started
    save()
    pathlib.Path('/content/p5-away-1e7-gpu-1394.exit').write_text('0')
