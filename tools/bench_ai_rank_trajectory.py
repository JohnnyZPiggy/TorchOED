"""Issue #815: diagnose accumulated §157 drift along public solver moves."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch as t
from torchoed import approximate_design
from bench_ai_rank_update import dense, update
t.set_num_threads(1)


def checkpoint(F, w, C, state, step):
    L, s, tau = dense(F, w, C)
    H = t.cholesky_inverse(L)
    reference = H, F @ H, s, tau
    pairs = list(zip(('H', 'R', 's', 'tau'), state, reference))
    recurrent_beta, reference_beta = state[3]/state[2].max(), tau/s.max()
    pairs.append(('beta', recurrent_beta, reference_beta))
    errors, failures = {}, []
    for name, actual, expected in pairs:
        errors[name] = dict(max_absolute=float((actual-expected).abs().max()),
                           relative_max_norm=float((actual-expected).abs().max()/expected.abs().max()))
        try:
            t.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        except AssertionError as exc:
            failures.append(name+': '+str(exc))
    return dict(step=step, status='FAIL' if failures else 'PASS', errors=errors, failures=failures,
                recurrent_bound=float(recurrent_beta), reference_bound=float(reference_beta))


if __name__ == '__main__':
    started = time.perf_counter()
    m, seed = map(int, sys.argv[1:])
    X=2*t.rand(m,3,generator=t.Generator().manual_seed(seed),dtype=t.float64)-1
    x,y,z=X.unbind(1)
    F=t.stack((t.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
    git = lambda *args: subprocess.check_output(['git', *args], text=True).strip()
    result = dict(m=m, seed=seed, source_sha=git('rev-parse','HEAD'),
        script_sha=git('log','-1','--format=%H','--','tools/bench_ai_rank_trajectory.py'),
        python=platform.python_version(), torch=t.__version__, threads=t.get_num_threads(),
        OMP=os.environ['OMP_NUM_THREADS'], MKL=os.environ['MKL_NUM_THREADS'], status='PASS', criteria={})
    for criterion in ('A', 'I'):
        tick = time.perf_counter()
        w = F.new_full((m,), 1/m)
        B = t.eye(10, dtype=F.dtype) if criterion == 'A' else F.mT @ F / m
        C = t.linalg.cholesky(B)
        L, s, tau = dense(F, w, C)
        H = t.cholesky_inverse(L)
        state = H, F @ H, s, tau
        moves, checks = [], []
        stop = 'MAX_STEPS'
        for _ in range(200):
            proposal = approximate_design(F, criterion, max_iter=1, initial_weights=w,
                                          **({'B': B} if criterion == 'I' else {}))
            next_w = proposal['weights']
            delta = next_w - w
            if bool((delta == 0).all()):
                stop = 'UNCHANGED_WEIGHTS'
                break
            receiver, donor = int(delta.argmax()), int(delta.argmin())
            alpha = delta[receiver]
            state = update(F, B, state, receiver, donor, alpha)
            w = next_w
            step = len(moves) + 1
            moves.append(dict(step=step, receiver=receiver, donor=donor,
                              positive_delta=float(alpha), negative_delta=float(delta[donor])))
            if step in (1, 50, 100, 200):
                checks.append(checkpoint(F, w, C, state, step))
        steps = len(moves)
        if not checks or checks[-1]['step'] != steps:
            checks.append(checkpoint(F, w, C, state, steps))
        status = 'PASS' if all(c['status'] == 'PASS' for c in checks) else 'FAIL'
        result['criteria'][criterion] = dict(status=status, actual_steps=steps, stop_reason=stop,
            moves=moves, checkpoints=checks, elapsed_seconds=time.perf_counter()-tick,
            last_production_iterations=proposal['iterations'],
            last_production_efficiency_bound=proposal['efficiency_bound'])
        if status == 'FAIL': result['status'] = 'FAIL'
    result['elapsed_seconds'] = time.perf_counter()-started
    print(json.dumps(result, allow_nan=False))
