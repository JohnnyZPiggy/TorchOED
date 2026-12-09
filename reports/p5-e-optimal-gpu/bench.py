"""Same-host CPU vs CUDA float64 e_optimal_design (§177) benchmark to N=10^6 for #1268."""
import datetime, hashlib, json, os, pathlib, platform, signal, subprocess, sys, threading, time, traceback
import torch as t

t.set_num_threads(os.cpu_count())
root = pathlib.Path('/content/torchoed1268')
source = '65d812a9592c4cb89d27b394360945f20cbebf66'
out = pathlib.Path('/content/e-optimal-gpu-1268-results.json')
started = time.monotonic()
deadline = started + 7200
GRID = [('Q', 10**4 + 1), ('Q', 10**5 + 1), ('Q', 10**6 + 1),
        ('R', 10**4), ('R', 10**5), ('R', 10**6)]
rows = [dict(model=m, N=N, device=dev, status='NOT_RUN') for m, N in GRID for dev in ('cuda', 'cpu')]
data = dict(
    status='RUNNING', source_sha=source, driver_commit=os.environ['SAE_CANDIDATE_SHA'],
    tol=0.0, max_iter=1000, rows=rows,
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
        raise ScienceTimeout('7200s science budget reached')
    raise RowTimeout('900s row budget reached')


def save():
    pairs = []
    for m, N in GRID:
        rc = next((r for r in rows if (r['model'], r['N'], r['device']) == (m, N, 'cuda') and r['status'] == 'PASS'), None)
        rp = next((r for r in rows if (r['model'], r['N'], r['device']) == (m, N, 'cpu') and r['status'] == 'PASS'), None)
        if rc and rp:
            pairs.append(dict(
                model=m, N=N,
                abs_value_diff=abs(rc['value'] - rp['value']),
                abs_upper_diff=abs(rc['upper'] - rp['upper']),
                cuda_cpu_speed_ratio=rp['seconds'] / rc['seconds'],
            ))
    data['pair_comparisons'] = pairs
    raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    tmp = out.with_suffix('.json.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, out)
    side = out.with_suffix('.sha256')
    tmp = side.with_suffix('.sha256.tmp')
    tmp.write_text(hashlib.sha256(raw).hexdigest())
    os.replace(tmp, side)


signal.signal(signal.SIGALRM, timeout)
signal.setitimer(signal.ITIMER_REAL, 7200)
current = None
done_event = threading.Event()
threading.Thread(
    target=lambda: [print(f"[keepalive] {time.monotonic()-started:.0f}s cur={current and (current['model'], current['N'], current['device'])}", flush=True)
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
    for model, N in GRID:
        if model == 'Q':
            x = t.linspace(-1.0, 1.0, N, dtype=t.float64)
            F_cpu = t.stack([t.ones_like(x), x, x * x], dim=1)
        else:
            F_cpu = t.randn(N, 10, generator=t.Generator().manual_seed(0), dtype=t.float64)
        F_cuda = None
        for dev in ('cuda', 'cpu'):
            if time.monotonic() >= deadline:
                raise ScienceTimeout('7200s science budget reached')
            current = next(r for r in rows if (r['model'], r['N'], r['device']) == (model, N, dev))
            current.update(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            save()
            signal.setitimer(signal.ITIMER_REAL, min(900, deadline - time.monotonic()))
            tick = time.perf_counter()
            try:
                if dev == 'cuda':
                    F_cuda = F_cpu.to('cuda')
                    t.cuda.synchronize()
                    t.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                res = e_optimal_design(F_cuda if dev == 'cuda' else F_cpu, tol=0.0, max_iter=1000)
                if dev == 'cuda':
                    t.cuda.synchronize()
                elapsed = time.perf_counter() - tick
                iters = int(res['iterations'])
                val, upper, eb = float(res['value']), float(res['upper']), float(res['efficiency_bound'])
                upd = dict(
                    status='PASS', seconds=elapsed, seconds_per_iter=elapsed / iters,
                    iterations=iters, value=val, upper=upper, efficiency_bound=eb,
                    peak_gpu_bytes=t.cuda.max_memory_allocated() if dev == 'cuda' else 0,
                )
                if model == 'Q':
                    upd['oracle_le_0_2'] = bool(val <= 0.2 + 1e-12)
                current.update(upd)
                print(f"[row] {model} N={N} {dev}: {elapsed:.3f}s ({elapsed/iters*1e3:.3f}ms/it) val={val:.6f} up={upper:.6f} eb={eb:.6f}", flush=True)
            except ScienceTimeout:
                raise
            except Exception as exc:
                current.update(status='BLOCKED', seconds=time.perf_counter() - tick, error=type(exc).__name__, exception=traceback.format_exc())
            finally:
                signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
                save()
        del F_cpu, F_cuda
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
    pathlib.Path('/content/e-optimal-gpu-1268.exit').write_text('0')
