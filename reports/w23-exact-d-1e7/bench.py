"""#946 frozen exact-D scale calls; CPU-generator starts; no repeated cells."""
import json,math,os,pathlib,platform,resource,subprocess,sys,time,traceback
root=pathlib.Path('/content/torchoed946');source='b4ba51baca6b281c3fe1841b74cdd36a1308f734';MAX=2**30
if '--cell' in sys.argv:
    import torch as t
    t.set_num_threads(os.cpu_count());sys.path.insert(0,str(root/'src'))
    from torchoed import optimal_design,polynomial_features,exact_information,d_optimality
    m,seed=int(sys.argv[2]),int(sys.argv[3]);dev=sys.argv[4];row=dict(status='BLOCKED');tick=None
    try:
        C=2*t.rand(m,5,dtype=t.float64,generator=t.Generator().manual_seed(seed))-1
        F=polynomial_features(C,2,max_elements=MAX)
        if dev=='cuda':t.cuda.synchronize();t.cuda.reset_peak_memory_stats()
        tick=time.perf_counter();r=optimal_design(F.to(dev),42,criterion='D',restarts=1,generator=t.Generator().manual_seed(seed),max_elements=MAX)
        if dev=='cuda':t.cuda.synchronize()
        seconds=time.perf_counter()-tick;ids=r['ids'].cpu();M=exact_information(F,ids,max_elements=MAX);shared=float(d_optimality(M));objective=float(r['objective'])
        row.update(status='PASS',seconds=seconds,objective=objective,efficiency_floor=r['efficiency_lower_bound'],ids=ids.tolist(),shared_cpu_score=shared,returned_vs_shared_difference=objective-shared,returned_vs_shared_pass=math.isclose(objective,shared,rel_tol=1e-10,abs_tol=0))
    except Exception:row.update(status='BLOCKED',exception=traceback.format_exc(),seconds_until_error=time.perf_counter()-tick if tick else None)
    row.update(peak_gpu_bytes=t.cuda.max_memory_allocated() if dev=='cuda' and t.cuda.is_initialized() else None,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    print(json.dumps(row,allow_nan=False));sys.exit(0)
import torch as t
t.set_num_threads(os.cpu_count());start=time.monotonic();out=pathlib.Path('/content/g1-crossover.json')
rows=[dict(m=m,seed=seed,path=dev,status='NOT_RUN') for m in [10**6,10**7] for seed in range(3) for dev in ['cpu','cuda']]
data=dict(status='RUNNING',source_sha=source,adapter_sha=os.environ['SAE_CANDIDATE_SHA'],rows=rows,comparisons=[],max_elements=MAX,science_limit_seconds=21540,device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,threads=t.get_num_threads(),cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))
def save():out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
save();halt=False;current=None
try:
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(root)],check=True,timeout=120)
    subprocess.run(['git','checkout','--detach','-q',source],cwd=root,check=True,timeout=90)
    data['checkout_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    for m in [10**6,10**7]:
        for seed in range(3):
            for dev in (['cpu','cuda'] if seed%2==0 else ['cuda','cpu']):
                current=next(r for r in rows if (r['m'],r['seed'],r['path'])==(m,seed,dev));remaining=21540-(time.monotonic()-start)
                if halt or remaining<=0:current['reason']='required re-score check failed' if halt else 'global science budget exhausted';continue
                current.update(status='RUNNING',started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat());save();tick=time.monotonic();limit=min(7200,remaining)
                try:
                    r=subprocess.run([sys.executable,__file__,'--cell',str(m),str(seed),dev],cwd=root,capture_output=True,text=True,timeout=limit)
                    if r.returncode:current.update(status='BLOCKED',exception=r.stderr,child_exit_code=r.returncode)
                    else:current.update(json.loads(r.stdout))
                except subprocess.TimeoutExpired:current.update(status='BLOCKED',exception=f'TimeoutExpired: child exceeded {limit:.6f}s wall limit',time_limit_seconds=limit)
                current['child_wall_seconds']=time.monotonic()-tick;save();print(json.dumps({k:current.get(k) for k in ['m','seed','path','status','seconds']}),flush=True)
                if current['status']=='PASS' and not current['returned_vs_shared_pass']:halt=True
            cpu,gpu=[next(r for r in rows if (r['m'],r['seed'],r['path'])==(m,seed,d)) for d in ['cpu','cuda']]
            if cpu['status']==gpu['status']=='PASS':
                passed=math.isclose(cpu['shared_cpu_score'],gpu['shared_cpu_score'],rel_tol=1e-10,abs_tol=0)
                data['comparisons'].append(dict(m=m,seed=seed,status='PASS' if passed else 'FAIL',objective_difference=cpu['shared_cpu_score']-gpu['shared_cpu_score'],ids_equal=cpu['ids']==gpu['ids'],ids_multiset_equal=sorted(cpu['ids'])==sorted(gpu['ids']),cpu_over_cuda=cpu['seconds']/gpu['seconds']));halt=halt or not passed
            else:data['comparisons'].append(dict(m=m,seed=seed,status='NOT_RUN',reason='at least one path has no returned design'))
            save()
    data['status']='PASS' if all(r['status']=='PASS' and r.get('returned_vs_shared_pass') for r in rows) and all(c['status']=='PASS' for c in data['comparisons']) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED',error=traceback.format_exc())
    if current is not None and current['status']=='RUNNING':current.update(status='BLOCKED',exception=data['error'])
finally:data['science_seconds']=time.monotonic()-start;save()
