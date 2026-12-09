"""Same-host CPU vs CUDA float64 e_optimal_design entropic vs adaptive to N=10^6 (#1364)."""
import datetime, hashlib, json, os, pathlib, platform, signal, subprocess, sys, threading, time, traceback
import torch as t

t.set_num_threads(os.cpu_count())
root = pathlib.Path('/content/torchoed1364')
source = 'e9bbeb930a6efc8225ea182563a5af1605a7182b'
out = pathlib.Path('/content/e-optimal-entropic-gpu-1364-results.json')
started = time.monotonic()
deadline = started + 5400
ROW_CAP = 1800
GRID_CUDA = [
    ('Q', 10**4 + 1), ('R', 10**4),
    ('Q', 10**5 + 1), ('R', 10**5),
    ('Q', 10**6 + 1), ('R', 10**6),
]
GRID_CPU = [
    ('Q', 10**4 + 1), ('R', 10**4),
    ('Q', 10**5 + 1), ('R', 10**5),
]
METHODS = ('entropic', 'adaptive')
rows = (
    [dict(model=m, N=N, method=meth, device='cuda', status='NOT_RUN') for m, N in GRID_CUDA for meth in METHODS]
    + [dict(model=m, N=N, method=meth, device='cpu', status='NOT_RUN') for m, N in GRID_CPU for meth in METHODS]
)
data = dict(
    status='RUNNING', source_sha=source, driver_commit=os.environ['SAE_CANDIDATE_SHA'],
    tol=1e-3, max_iter=200_000, row_cap_seconds=ROW_CAP, methods=list(METHODS), rows=rows,
    device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
    environment=dict(
        python=platform.python_version(), torch=t.__version__, cuda=t.version.cuda,
        threads=t.get_num_threads(),
        cpu=next(l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
    ),
)


class RowTimeout(TimeoutError):
    pass


class ScienceTimeout(TimeoutError):
    pass


def timeout(*_):
    if time.monotonic() >= deadline:
        raise ScienceTimeout('5400s science budget reached')
    raise RowTimeout(f'{ROW_CAP}s row budget reached')


def extract_partial(exc):
    tb = exc.__traceback__
    partial = {}
    while tb is not None:
        if tb.tb_frame.f_code.co_name == 'e_optimal_design':
            loc = tb.tb_frame.f_locals
            if 'T' in loc:
                partial['partial_iterations'] = int(loc['T'])
            if 'L' in loc and 'U' in loc:
                L, U = float(loc['L']), float(loc['U'])
                partial['partial_value'] = L
                partial['partial_upper'] = U
                partial['partial_efficiency_bound'] = L / U if U > 0.0 else 0.0
            break
        tb = tb.tb_next
    return partial


def save():
    pairs, meth_cmp = [], []
    for m, N in GRID_CPU:
        for meth in METHODS:
            rc = next((r for r in rows if (r['model'], r['N'], r['method'], r['device']) == (m, N, meth, 'cuda') and r['status'] == 'PASS'), None)
            rp = next((r for r in rows if (r['model'], r['N'], r['method'], r['device']) == (m, N, meth, 'cpu') and r['status'] == 'PASS'), None)
            if rc and rp:
                pairs.append(dict(
                    model=m, N=N, method=meth,
                    abs_efficiency_bound_diff=abs(rc['efficiency_bound'] - rp['efficiency_bound']),
                    abs_value_diff=abs(rc['value'] - rp['value']),
                    abs_upper_diff=abs(rc['upper'] - rp['upper']),
                    cuda_cpu_speed_ratio=rp['seconds'] / rc['seconds'],
                ))
    for dev, grid in (('cuda', GRID_CUDA), ('cpu', GRID_CPU)):
        for m, N in grid:
            re = next((r for r in rows if (r['model'], r['N'], r['method'], r['device']) == (m, N, 'entropic', dev) and r['status'] == 'PASS'), None)
            ra = next((r for r in rows if (r['model'], r['N'], r['method'], r['device']) == (m, N, 'adaptive', dev) and r['status'] == 'PASS'), None)
            if re and ra and re['iterations'] > 0 and re['seconds'] > 0:
                meth_cmp.append(dict(
                    model=m, N=N, device=dev,
                    iter_ratio_adaptive_over_entropic=ra['iterations'] / re['iterations'],
                    time_ratio_adaptive_over_entropic=ra['seconds'] / re['seconds'],
                ))
    data['pair_comparisons'] = pairs
    data['method_comparisons'] = meth_cmp
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = out.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, out)
    side = out.with_suffix('.sha256')
    tmp = side.with_suffix('.sha256.tmp')
    tmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(tmp, side)


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, 5400)
current = None
done_event = threading.Event()
threading.Thread(
    target=lambda: [print(f"[keepalive] {time.monotonic()-started:.0f}s cur={current and (current['model'], current['N'], current['method'], current['device'])}", flush=True)
                    for _ in iter(lambda: done_event.wait(180), True)],
    daemon=True,
).start()
save()
try:
    subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(root)], check=True, timeout=120)
    subprocess.run(['git', 'checkout', '--detach', '-q', source], cwd=root, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    sys.path.insert(0, str(root / 'src'))
    from torchoed import e_optimal_design
    for dev, grid in (('cuda', GRID_CUDA), ('cpu', GRID_CPU)):
        for model, N in grid:
            if time.monotonic() >= deadline:
                raise ScienceTimeout('5400s science budget reached')
            if model == 'Q':
                x = t.linspace(-1.0, 1.0, N, dtype=t.float64)
                F_cpu = t.stack([t.ones_like(x), x, x * x], dim=1)
            else:
                F_cpu = t.randn(N, 10, generator=t.Generator().manual_seed(0), dtype=t.float64)
            F_dev = F_cpu.to('cuda') if dev == 'cuda' else F_cpu
            if dev == 'cuda':
                t.cuda.synchronize()
            for method in METHODS:
                if time.monotonic() >= deadline:
                    raise ScienceTimeout('5400s science budget reached')
                current = next(r for r in rows if (r['model'], r['N'], r['method'], r['device']) == (model, N, method, dev))
                current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                save()
                signal.setitimer(signal.ITIMER_REAL, min(ROW_CAP, max(1.0, deadline - time.monotonic())))
                tick = time.perf_counter()
                try:
                    if dev == 'cuda':
                        t.cuda.synchronize()
                        t.cuda.reset_peak_memory_stats()
                    tick = time.perf_counter()
                    res = e_optimal_design(F_dev, tol=1e-3, max_iter=200_000, method=method)
                    if dev == 'cuda':
                        t.cuda.synchronize()
                    elapsed = time.perf_counter() - tick
                    iters = int(res['iterations'])
                    val, upper, eb = float(res['value']), float(res['upper']), float(res['efficiency_bound'])
                    upd = dict(
                        status='PASS', seconds=elapsed, seconds_per_iter=elapsed / max(1, iters),
                        iterations=iters, value=val, upper=upper, efficiency_bound=eb,
                        peak_gpu_bytes=t.cuda.max_memory_allocated() if dev == 'cuda' else 0,
                    )
                    if model == 'Q':
                        upd['oracle_le_0_2'] = bool(val <= 0.2 + 1e-12)
                    current.update(upd)
                    print(f"[row] {model} N={N} {method} {dev}: {elapsed:.3f}s it={iters} val={val:.6f} up={upper:.6f} eb={eb:.6f}", flush=True)
                except ScienceTimeout as exc:
                    partial = extract_partial(exc)
                    current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error='ScienceTimeout', **partial)
                    print(f"[row] {model} N={N} {method} {dev}: BLOCKED ScienceTimeout {partial}", flush=True)
                    raise
                except Exception as exc:
                    partial = extract_partial(exc)
                    current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error=type(exc).__name__, exception=traceback.format_exc(), **partial)
                    print(f"[row] {model} N={N} {method} {dev}: BLOCKED {type(exc).__name__} {partial}: {exc}", flush=True)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
                    save()
            del F_cpu, F_dev
            if dev == 'cuda':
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
    pathlib.Path('/content/e-optimal-entropic-gpu-1364.exit').write_text('0')
