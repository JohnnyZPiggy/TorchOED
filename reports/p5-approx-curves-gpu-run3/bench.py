"""Frozen CUDA-only float64 m=10^7 remaining 9 rows (run 3) for #1227."""
import datetime, hashlib, json, os, pathlib, platform, signal, subprocess, sys, threading, time, traceback
import torch as t

t.set_num_threads(os.cpu_count())
root = pathlib.Path('/content/torchoed1227')
source = '71f32e37e86231273071950228c583cd7e22c007'
out = pathlib.Path('/content/approx-curves-run3-results.json')
started = time.monotonic()
deadline = started+7200
rows = ([dict(m=10000000, seed=0, criterion='A', method='away', device='cuda', status='NOT_RUN')]
        + [dict(m=10000000, seed=seed, criterion=c, method=method, device='cuda', status='NOT_RUN')
           for seed in (1, 2) for c in ('D', 'A') for method in ('pairwise', 'away')])
data = dict(status='RUNNING', source_sha=source, driver_commit=os.environ['SAE_CANDIDATE_SHA'],
            rows=rows, device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
            environment=dict(python=platform.python_version(), torch=t.__version__, cuda=t.version.cuda,
                             threads=t.get_num_threads(), cpu=next(l.split(':', 1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))


class RowTimeout(TimeoutError):
    pass


class ScienceTimeout(TimeoutError):
    pass


def timeout(*_):
    if time.monotonic() >= deadline:
        raise ScienceTimeout('7200s science budget reached')
    raise RowTimeout('1200s row budget reached')


def save():
    passed = [r for r in rows if r['status'] == 'PASS']
    devices, methods = [], []
    for r in passed:
        for dimension, other, target in [('device', 'cpu', devices), ('method', 'pairwise', methods)]:
            if r[dimension] == other:
                continue
            match = next((q for q in passed if all(q[k] == r[k] for k in ('m', 'seed', 'criterion', 'method', 'device') if k != dimension) and q[dimension] == other), None)
            if match is not None:
                target.append({k: r[k] for k in ('m', 'seed', 'criterion', 'method', 'device')} |
                              dict(relative_value_difference=abs(r['value']-match['value'])/abs(match['value']),
                                   both_bounds_met=r['efficiency_bound'] >= 1-1e-6 and match['efficiency_bound'] >= 1-1e-6))
    data.update(device_agreements=devices, method_agreements=methods)
    raw = (json.dumps(data, indent=2, allow_nan=False)+'\n').encode()
    temporary = out.with_suffix('.json.tmp')
    temporary.write_bytes(raw)
    os.replace(temporary, out)
    sidecar = out.with_suffix('.sha256')
    temporary = sidecar.with_suffix('.sha256.tmp')
    temporary.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(temporary, sidecar)


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, 7200)
current = None
done_event = threading.Event()
threading.Thread(target=lambda: [print(f"[keepalive] {time.monotonic()-started:.0f}s cur={current and (current['seed'], current['criterion'], current['method'])}", flush=True) for _ in iter(lambda: done_event.wait(240), True)], daemon=True).start()
save()
try:
    subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', '-q', 'https://github.com/JohnnyZPiggy/TorchOED.git', str(root)], check=True, timeout=120)
    subprocess.run(['git', 'checkout', '--detach', '-q', source], cwd=root, check=True, timeout=90)
    data['checkout_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    sys.path.insert(0, str(root/'src'))
    from torchoed import approximate_design
    for m, seeds, criteria, devices in ((10000000, range(3), ('D', 'A'), ('cuda',)),):
        for seed in seeds:
            F = t.randn(m, 10, generator=t.Generator().manual_seed(seed), dtype=t.float64)
            cuda_F = None
            for criterion in criteria:
                for method in ('pairwise', 'away'):
                    if seed == 0 and (criterion, method) != ('A', 'away'): continue
                    for device in devices:
                        if time.monotonic() >= deadline:
                            raise ScienceTimeout('7200s science budget reached')
                        current = next(r for r in rows if (r['m'], r['seed'], r['criterion'], r['method'], r['device']) == (m, seed, criterion, method, device))
                        current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                        save()
                        signal.setitimer(signal.ITIMER_REAL, min(1200, deadline-time.monotonic()))
                        tick = time.perf_counter()
                        try:
                            if device == 'cuda':
                                if cuda_F is None: cuda_F = F.to('cuda')
                                t.cuda.synchronize()
                                t.cuda.reset_peak_memory_stats()
                            tick = time.perf_counter()
                            result = approximate_design(cuda_F if device == 'cuda' else F, criterion, tol=1e-6, method=method)
                            if device == 'cuda':
                                t.cuda.synchronize()
                            elapsed = time.perf_counter()-tick
                            bound = result['efficiency_bound']
                            current.update(status='PASS' if bound >= 1-1e-6 else 'BLOCKED', seconds=elapsed,
                                           iterations=result['iterations'], efficiency_bound=bound, value=float(result['value']),
                                           peak_gpu_bytes=t.cuda.max_memory_allocated() if device == 'cuda' else 0)
                        except ScienceTimeout:
                            raise
                        except Exception as exc:
                            current.update(status='BLOCKED', seconds=time.perf_counter()-tick, error=type(exc).__name__, exception=traceback.format_exc())
                        finally:
                            signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.monotonic()))
                            save()
            del F, cuda_F; t.cuda.empty_cache()
    data['status'] = 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED', exception=traceback.format_exc())
    if current is not None and current['status'] == 'RUNNING':
        current.update(status='BLOCKED', exception=data['exception'])
finally:
    done_event.set()
    signal.setitimer(signal.ITIMER_REAL, 0)
    data['science_seconds'] = time.monotonic()-started
    save()
    pathlib.Path('/content/g1-driver-1227.exit').write_text('0')
