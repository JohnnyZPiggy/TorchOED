"""#1634 frozen exact D unstructured CPU/CUDA cells, seed 0."""
import hashlib, json, os, pathlib, platform, signal, subprocess, sys, time, traceback
import torch as t
t.set_num_threads(os.cpu_count());started=time.monotonic();p=pathlib.Path('/content/g1-crossover.json')
source='14a946afcf7262865283fdb55a00aa0dc5e96aad'
cells=[('U',m,'D') for m in (100000,300000,1000000)]
rows=[dict(case=kind,m=m,criterion=c,path=d,status='NOT_RUN') for kind,m,c in cells for d in ['cpu','cuda']]
data=dict(status='RUNNING',source_sha=source,adapter_sha=os.environ['SAE_CANDIDATE_SHA'],rows=rows,comparisons=[],device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,threads=t.get_num_threads(),cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))
def save():
    raw=(json.dumps(data,indent=2,allow_nan=False)+'\n').encode()
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(raw);tmp.replace(p)
    tmp.write_text(hashlib.sha256(raw).hexdigest()+'\n')
    tmp.replace(p.with_suffix('.sha256'))
def timeout(*_):raise TimeoutError('first of7200s pair/6950s science budget reached')
def sync(d):
    if d=='cuda':t.cuda.synchronize()
signal.signal(signal.SIGALRM,timeout);current=None;save()
try:
    repo=pathlib.Path('/content/torchoed-1634')
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(repo)],check=True,timeout=120)
    subprocess.run(['git','checkout','--detach','-q',source],cwd=repo,check=True,timeout=90)
    data['checkout_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();sys.path.insert(0,str(repo/'src'))
    from torchoed import optimal_design,polynomial_features,exact_information,d_optimality
    for kind,m,c in cells:
        remaining=6950-(time.monotonic()-started)
        if remaining<=0:raise TimeoutError('6950s science budget')
        signal.setitimer(signal.ITIMER_REAL,remaining)
        C=2*t.rand(m,5,dtype=t.float64,generator=t.Generator().manual_seed(0))-1
        F=polynomial_features(C,2,max_elements=2**27);n=42;options=dict(restarts=1,max_elements=2**27)
        for d in (['cpu','cuda'] if m==100000 else ['cuda']):
            current=next(r for r in rows if (r['case'],r['m'],r['criterion'],r['path'])==(kind,m,c,d));
            if current['status']=='PASS':continue
            current.update(status='RUNNING',adapter_sha=os.environ['SAE_CANDIDATE_SHA']);save()
            try:
                sync(d)
                if d=='cuda':t.cuda.reset_peak_memory_stats()
                tick=time.perf_counter();args={k:v.to(d) if isinstance(v,t.Tensor) else v for k,v in options.items()}
                r=optimal_design(F.to(d),n,criterion=c,generator=t.Generator().manual_seed(0),**args);sync(d);seconds=time.perf_counter()-tick
                ids=r['ids'].cpu();X=F[ids]
                M=exact_information(X,t.arange(n),max_elements=2**27)
                score=float(d_optimality(M))
                current.update(status='PASS',seconds=seconds,objective=r['objective'],efficiency_floor=r['efficiency_lower_bound'],ids=ids.tolist(),shared_cpu_score=score,returned_vs_shared_difference=r['objective']-score,returned_vs_shared_pass=abs(r['objective']-score)<=1e-10*abs(score),peak_gpu_bytes=t.cuda.max_memory_allocated() if d=='cuda' else 0)
                save()
            except TimeoutError:
                raise
            except Exception:
                current.update(status='BLOCKED',exception=traceback.format_exc());save()
        cpu,gpu=[next(r for r in rows if (r['case'],r['m'],r['criterion'],r['path'])==(kind,m,c,d)) for d in ['cpu','cuda']]
        if m>100000:
            cpu['reason']='CPU pair out of scope'
            data['comparisons'].append(dict(case=kind,m=m,criterion=c,status='NOT_RUN',reason='CPU pair out of scope'));save();continue
        if cpu['status']!='PASS' or gpu['status']!='PASS':
            data['comparisons'].append(dict(case=kind,m=m,criterion=c,status='NOT_RUN',reason='one path failed'));save();continue
        difference=cpu['shared_cpu_score']-gpu['shared_cpu_score'];passed=cpu['ids']==gpu['ids'] and abs(difference)<=1e-10*abs(cpu['shared_cpu_score'])
        data['comparisons'].append(dict(case=kind,m=m,criterion=c,ids_equal=cpu['ids']==gpu['ids'],ids_multiset_equal=sorted(cpu['ids'])==sorted(gpu['ids']),objective_difference=difference,status='PASS' if passed else 'FAIL',cpu_over_cuda=cpu['seconds']/gpu['seconds'],timing_comparable=True,timing_reason='same current allocation'));save()
    data['status']='PASS' if all(r['status']=='PASS' and r['returned_vs_shared_pass'] for r in rows if r['path']=='cuda' or r['m']==100000) and data['comparisons'][0]['status']=='PASS' else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED',error=traceback.format_exc())
    if current is not None and current['status']=='RUNNING':current.update(status='BLOCKED',exception=data['error'])
finally:
    signal.setitimer(signal.ITIMER_REAL,0);data['science_seconds']=time.monotonic()-started;save()
