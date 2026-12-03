"""#879 frozen exact A/I and structured CPU/CUDA cells, no repeats."""
import json, os, pathlib, platform, signal, subprocess, sys, time, traceback
import torch as t
t.set_num_threads(os.cpu_count());started=time.monotonic();p=pathlib.Path('/content/g1-crossover.json')
source='a10b24f067c7137cb3d0da6b93689e79e48272a2'
cells=[(kind,m,c) for kind,m,cs in [('U',1000,'AI'),('U',10000,'AI'),('U',100000,'AI'),('B4',81,'DAI'),('S4',81,'DAI')] for c in cs]
rows=[dict(case=kind,m=m,criterion=c,path=d,status='NOT_RUN') for kind,m,c in cells for d in ['cpu','cuda']]
rows[0]={'case': 'U', 'm': 1000, 'criterion': 'A', 'path': 'cpu', 'status': 'PASS', 'seconds': 9.343801406999972, 'objective': -2.510823127661869, 'efficiency_floor': 0.9322530096215504, 'ids': [952, 11, 82, 223, 277, 51, 854, 579, 97, 649, 133, 241, 454, 400, 181, 890, 114, 938, 442, 779, 917, 210, 620, 956, 572, 673, 681, 169, 426, 652, 215, 775, 368, 337, 912, 584, 658, 532, 654, 246, 66, 96], 'shared_cpu_score': -2.510823127661869, 'returned_vs_shared_difference': 0.0, 'returned_vs_shared_pass': True, 'peak_gpu_bytes': 0, 'adapter_sha': 'c54602124960d1ca30b279d8762bbbece696e2f0', 'origin': 'previous allocation per Architect ruling;never rerun'}
data=dict(status='RUNNING',source_sha=source,adapter_sha=os.environ['SAE_CANDIDATE_SHA'],rows=rows,comparisons=[],device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,threads=t.get_num_threads(),cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))
def save():p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def timeout(*_):raise TimeoutError('first of7200s pair/18000s science budget reached')
def sync(d):
    if d=='cuda':t.cuda.synchronize()
signal.signal(signal.SIGALRM,timeout);current=None;save()
try:
    repo=pathlib.Path('/content/torchoed879')
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(repo)],check=True,timeout=120)
    subprocess.run(['git','checkout','--detach','-q',source],cwd=repo,check=True,timeout=90)
    data['checkout_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();sys.path.insert(0,str(repo/'src'))
    from torchoed import optimal_design,polynomial_features,exact_information,d_optimality,a_optimality,i_optimality
    reference={'B4':dict(D=32.95803107277601,A=-1.6387385605965425,I=-.5895762572514831),'S4':dict(D=31.02750714031874,A=-3.592435785724454,I=-1.1799983713055593)}
    for index,(kind,m,c) in enumerate(cells):
        remaining=18000-(time.monotonic()-started)
        if remaining<=0:raise TimeoutError('18000s science budget')
        signal.setitimer(signal.ITIMER_REAL,min(7200,remaining))
        if kind=='U':
            C=2*t.rand(m,5,dtype=t.float64,generator=t.Generator().manual_seed(0))-1;F=polynomial_features(C,2,max_elements=2**27);n=42;options=dict(restarts=1,max_elements=2**27)
        else:
            C=t.cartesian_prod(*[t.tensor([-1.,0.,1.],dtype=t.float64)]*4);F=polynomial_features(C,2);n=24
            if kind=='B4':F=F[:,1:];options=dict(blocks=[8]*3)
            else:options=dict(whole_plots=[4]*6,hard=C[:,0].long(),eta=1.)
        B=(F-F.mean(0)).T@(F-F.mean(0))/m if kind=='B4' else F.T@F/m
        for d in (['cpu','cuda'] if index%2==0 else ['cuda','cpu']):
            current=next(r for r in rows if (r['case'],r['m'],r['criterion'],r['path'])==(kind,m,c,d));
            if current['status']=='PASS':continue
            current.update(status='RUNNING',adapter_sha=os.environ['SAE_CANDIDATE_SHA']);save()
            try:
                sync(d)
                if d=='cuda':t.cuda.reset_peak_memory_stats()
                tick=time.perf_counter();args={k:v.to(d) if isinstance(v,t.Tensor) else v for k,v in options.items()}
                r=optimal_design(F.to(d),n,criterion=c,generator=t.Generator().manual_seed(0),**args);sync(d);seconds=time.perf_counter()-tick
                ids=r['ids'].cpu();X=F[ids]
                if kind=='B4':X=t.cat([v-v.mean(0) for v in X.split(8)])
                if kind=='S4':
                    Z=t.repeat_interleave(t.eye(6,dtype=t.float64),4,dim=0);L=t.linalg.cholesky(t.eye(24,dtype=t.float64)+Z@Z.T);X=t.linalg.solve_triangular(L,X,upper=False)
                M=exact_information(X,t.arange(n),max_elements=2**27)
                score=float(d_optimality(M) if c=='D' else a_optimality(M) if c=='A' else i_optimality(M,B))
                current.update(status='PASS',seconds=seconds,objective=r['objective'],efficiency_floor=r['efficiency_lower_bound'],ids=ids.tolist(),shared_cpu_score=score,returned_vs_shared_difference=r['objective']-score,returned_vs_shared_pass=abs(r['objective']-score)<=1e-10*abs(score),peak_gpu_bytes=t.cuda.max_memory_allocated() if d=='cuda' else 0)
                if kind!='U' and d=='cpu':current.update(W12_reference=reference[kind][c],W12_difference=score-reference[kind][c],W12_pass=abs(score-reference[kind][c])<=1e-10*abs(reference[kind][c]))
                save()
            except TimeoutError:
                raise
            except Exception:
                current.update(status='BLOCKED',exception=traceback.format_exc());save()
        cpu,gpu=[next(r for r in rows if (r['case'],r['m'],r['criterion'],r['path'])==(kind,m,c,d)) for d in ['cpu','cuda']]
        if cpu['status']!='PASS' or gpu['status']!='PASS':
            data['comparisons'].append(dict(case=kind,m=m,criterion=c,status='NOT_RUN',reason='one path failed'));save();continue
        difference=cpu['shared_cpu_score']-gpu['shared_cpu_score'];passed=abs(difference)<=1e-10*abs(cpu['shared_cpu_score'])
        data['comparisons'].append(dict(case=kind,m=m,criterion=c,ids_equal=cpu['ids']==gpu['ids'],ids_multiset_equal=sorted(cpu['ids'])==sorted(gpu['ids']),objective_difference=difference,status='PASS' if passed else 'FAIL',cpu_over_cuda=cpu['seconds']/gpu['seconds'] if index else None,timing_comparable=bool(index),timing_reason='same current allocation' if index else 'CPU preserved from prior allocation;ratio NOT_RUN'));save()
    data['status']='PASS' if all(r['status']=='PASS' and r.get('returned_vs_shared_pass',True) and r.get('W12_pass',True) for r in rows) and all(r['status']=='PASS' for r in data['comparisons']) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED',error=traceback.format_exc())
    if current is not None and current['status']=='RUNNING':current.update(status='BLOCKED',exception=data['error'])
finally:
    signal.setitimer(signal.ITIMER_REAL,0);data['science_seconds']=time.monotonic()-started;save()
