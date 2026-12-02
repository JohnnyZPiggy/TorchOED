"""Frozen #811 adapter: import §157 kernels; measure one immutable-state move."""
import json, os, pathlib, platform, resource, subprocess, sys, time, statistics
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import torch as t
t.set_num_threads(1)
pin = '94e8fe62aedb22ebd56a418c423eb7e948ef6c35'
p = pathlib.Path('/content/g1-crossover.json'); started = time.monotonic()
rows = [dict(m=m, seed=seed, criterion=c, device=dev, status='NOT_RUN')
        for m in (10000,100000,1000000) for seed in range(5) for c in ('A','I') for dev in ('cpu','cuda')]
data = dict(status='FAIL', source_sha=pin, adapter_sha=os.environ['SAE_CANDIDATE_SHA'], rows=rows,
    cross_device=[], device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),
    environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,
        threads=t.get_num_threads(),interop_threads=t.get_num_interop_threads(),OMP=os.getenv('OMP_NUM_THREADS'),
        MKL=os.getenv('MKL_NUM_THREADS'),cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))

def save(): p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sync(dev):
    if dev == 'cuda': t.cuda.synchronize()
def budget():
    if time.monotonic()-started >= 900: raise TimeoutError('900s science budget')
def compare(pairs):
    errors, failures = {}, []
    for name, actual, expected in pairs:
        errors[name] = dict(max_absolute=float((actual-expected).abs().max()),
                           relative_max_norm=float((actual-expected).abs().max()/expected.abs().max()))
        try: t.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)
        except AssertionError as exc: failures.append(name+': '+str(exc))
    return dict(status='FAIL' if failures else 'PASS',errors=errors,failures=failures)

save()
current = None
try:
    repo = pathlib.Path('/content/torchoed811')
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(repo)],check=True,timeout=120)
    subprocess.run(['git','checkout','-q',pin],cwd=repo,check=True,timeout=30)
    data['checkout_sha'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    sys.path.insert(0,str(repo/'tools'))
    from bench_ai_rank_update import dense, update
    for m in (10000,100000,1000000):
        for seed in range(5):
            budget(); tick=time.perf_counter()
            X=2*t.rand(m,3,generator=t.Generator().manual_seed(seed),dtype=t.float64)-1
            x,y,z=X.unbind(1)
            Fcpu=t.stack((t.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
            wcpu=Fcpu.new_full((m,),1/m); generation=time.perf_counter()-tick
            tick=time.perf_counter(); Fgpu=Fcpu.to('cuda'); wgpu=wcpu.to('cuda'); sync('cuda')
            shared_transfer=time.perf_counter()-tick
            for criterion in ('A','I'):
                budget(); tick=time.perf_counter()
                Bcpu=t.eye(10,dtype=t.float64) if criterion=='A' else Fcpu.mT@Fcpu/m
                Ccpu=t.linalg.cholesky(Bcpu); L,s,tau=dense(Fcpu,wcpu,Ccpu); H=t.cholesky_inverse(L)
                initial_cpu=H,Fcpu@H,s,tau
                receiver,donor=int(s.argmax()),int(s.argmin()); alpha=float(wcpu[donor]/2)
                cpu_init=time.perf_counter()-tick; fresh={}
                for dev in (('cpu','cuda') if seed%2==0 else ('cuda','cpu')):
                    budget(); current=next(r for r in rows if (r['m'],r['seed'],r['criterion'],r['device'])==(m,seed,criterion,dev))
                    current.update(status='RUNNING',generation_seconds=generation,shared_transfer_seconds=shared_transfer,
                        receiver=receiver,donor=donor,alpha=alpha,load_before=os.getloadavg())
                    F,w=(Fcpu,wcpu) if dev=='cpu' else (Fgpu,wgpu)
                    sync(dev); tick=time.perf_counter(); B=Bcpu if dev=='cpu' else Bcpu.to(dev); sync(dev)
                    current['B_transfer_seconds']=time.perf_counter()-tick if dev=='cuda' else 0.
                    tick=time.perf_counter()
                    if dev=='cpu': C,initial=Ccpu,initial_cpu
                    else:
                        C=t.linalg.cholesky(B); L,s,tau=dense(F,w,C); H=t.cholesky_inverse(L); initial=H,F@H,s,tau
                    moved=w.clone(); moved[receiver]+=alpha; moved[donor]-=alpha; sync(dev)
                    current['initialization_seconds']=(cpu_init if dev=='cpu' else 0)+time.perf_counter()-tick
                    old=lambda:dense(F,moved,C)
                    new=lambda:update(F,B,initial,receiver,donor,alpha)
                    for _ in range(2): old(); new()
                    samples=dict(old=[],new=[]); memory=[]
                    for _ in range(5):
                        for name,call in ([('new',new),('old',old)] if seed%2 else [('old',old),('new',new)]):
                            budget(); sync(dev)
                            if dev=='cuda': t.cuda.reset_peak_memory_stats(); before=t.cuda.memory_allocated()
                            tick=time.perf_counter(); result=call(); sync(dev); samples[name].append(time.perf_counter()-tick)
                            if dev=='cuda': memory.append(dict(operation=name,before_bytes=before,peak_bytes=t.cuda.max_memory_allocated(),incremental_bytes=t.cuda.max_memory_allocated()-before))
                            del result
                    L,rs,rt=dense(F,moved,C); rh=t.cholesky_inverse(L); reference=rh,F@rh,rs,rt
                    candidate=new(); beta=rt/rs.max(); cbeta=candidate[3]/candidate[2].max()
                    pairs=list(zip(('H','R','s','tau'),candidate,reference))+[('beta',cbeta,beta)]
                    current.update(compare(pairs)); current.update(old_seconds=samples['old'],new_seconds=samples['new'],
                        ratio_old_over_new=statistics.median(samples['old'])/statistics.median(samples['new']),dense_tau=float(rt),dense_bound=float(beta),updated_bound=float(cbeta),gpu_memory=memory,
                        process_wide_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                    fresh[dev]=t.tensor([float(rt),float(beta)],dtype=t.float64); save()
                cross=dict(m=m,seed=seed,criterion=criterion)
                cross.update(compare([('tau',fresh['cuda'][0],fresh['cpu'][0]),('beta',fresh['cuda'][1],fresh['cpu'][1])])); data['cross_device'].append(cross); save()
    data['status']='PASS' if all(r['status']=='PASS' for r in rows+data['cross_device']) else 'FAIL'
except Exception as exc:
    data.update(status='TIMEOUT' if isinstance(exc,TimeoutError) else 'FAIL',error=repr(exc))
    if current is not None and current['status']=='RUNNING': current.update(status=data['status'],error=repr(exc))
finally:
    data['science_seconds']=time.monotonic()-started; save()
