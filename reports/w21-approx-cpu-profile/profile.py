"""Four frozen Windows CPU profiles; run from the repository root."""
import ctypes, datetime, json, os, pathlib, platform, subprocess, sys, time
p = pathlib.Path(__file__).resolve().parent; repo = p.parents[1]
sys.path[0] = str(repo/'src')  # Keep this required filename from shadowing stdlib profile.
import torch
from torchoed import approximate_design
torch.set_num_threads(1)
groups = dict(solve=['aten::linalg_cholesky', 'aten::linalg_cholesky_ex', 'aten::cholesky_inverse', 'aten::linalg_solve_triangular', 'aten::_linalg_check_errors', 'aten::linalg_solve', 'aten::linalg_solve_ex', 'aten::_linalg_solve_ex', 'aten::linalg_lu_factor_ex', 'aten::linalg_lu_solve'], matmul=['aten::mm', 'aten::mv', 'aten::addmv_', 'aten::matmul', 'aten::bmm', 'aten::dot', 'aten::outer'], reduction=['aten::sum', 'aten::max', 'aten::min', 'aten::argmax', 'aten::argmin', 'aten::all', 'aten::any'])
def peak_rss():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in 'peak_ws ws peak_paged paged peak_nonpaged nonpaged pagefile peak_pagefile'.split()]
    c = Counters(); c.cb = ctypes.sizeof(c)
    kernel = ctypes.WinDLL('kernel32'); kernel.GetCurrentProcess.restype = ctypes.c_void_p
    get = ctypes.WinDLL('psapi').GetProcessMemoryInfo; get.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not get(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb): raise ctypes.WinError()
    return c.peak_ws
if len(sys.argv) > 1:
    m, criterion = int(sys.argv[1]), sys.argv[2]
    X = 2*torch.rand(m, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)-1
    x,y,z = X.unbind(1); F = torch.stack((torch.ones_like(x),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
    begin = time.perf_counter()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        result = approximate_design(F, criterion, max_iter=200)
    wall = time.perf_counter()-begin; events = prof.key_averages(); total = sum(e.self_cpu_time_total for e in events)
    operators = [dict(key=e.key, calls=e.count, self_cpu_us=e.self_cpu_time_total, self_net_bytes=e.self_cpu_memory_usage) for e in events]
    print(json.dumps(dict(status='PASS',m=m,criterion=criterion,iterations=result['iterations'],value=float(result['value']),certificate=result['efficiency_bound'],converged=result['efficiency_bound']>=1-1e-9,profiled_wall_seconds=wall,total_self_cpu_us=total,top10=sorted(operators,key=lambda e:e['self_cpu_us'],reverse=True)[:10],shares={g:sum(e.self_cpu_time_total for e in events if e.key in keys)/total for g,keys in groups.items()},process_wide_peak_rss_bytes=peak_rss(),net_self_bytes_by_operator={e.key:e.self_cpu_memory_usage for e in events if e.self_cpu_memory_usage})),flush=True)
else:
    report = dict(source_sha='5d3c0e4e28f6fe326ed9a0b224abed01c31f5115',checkout_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),seed=0,max_iter=200,tol=1e-9,share_operator_keys=groups,environment=dict(python=sys.version,torch=torch.__version__,platform=platform.platform(),threads=torch.get_num_threads(),OMP_NUM_THREADS=os.getenv('OMP_NUM_THREADS'),MKL_NUM_THREADS=os.getenv('MKL_NUM_THREADS')),rows=[])
    report['harness_repair'] = 'Initial profile.py shadowed stdlib profile and recursively ran a case, causing duplicate JSON and contaminated profiles. Corrected sys.path before importing torch; discarded attempts retained in task scratch. Only the four clean frozen cases are reported; no numerical change.'
    for m in (10000,100000):
        for criterion in ('D','A'):
            load = json.loads(subprocess.check_output(['powershell','-NoProfile','-Command','Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,LoadPercentage | ConvertTo-Json -Compress'],text=True))
            command = [sys.executable,str(pathlib.Path(__file__).resolve()),str(m),criterion]
            utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
            try:
                run = subprocess.run(command,cwd=repo,capture_output=True,text=True,timeout=1800)
                row = json.loads(run.stdout) if run.returncode==0 else dict(status='FAIL',m=m,criterion=criterion,stdout=run.stdout)
                row.update(exit_code=run.returncode,stderr=run.stderr)
            except subprocess.TimeoutExpired:
                row = dict(status='TIMEOUT',m=m,criterion=criterion,limit_seconds=1800)
            row.update(command=command,load_before=load,started_utc=utc); report['rows'].append(row)
            (p/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            print(m,criterion,row['status'],row.get('profiled_wall_seconds'),flush=True)
            if row['status']=='FAIL': raise SystemExit(1)
