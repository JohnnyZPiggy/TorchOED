"""G4-GLM: frozen same-host CPU/CUDA cells, resume checkpoints, bounded runtime."""
import json, os, pathlib, resource, subprocess, sys, time
if '--cell' in sys.argv:
    sys.path.insert(0,str(pathlib.Path('src').resolve()))
    import torch as t
    from torchoed import glm_power, residual_bootstrap
    if sys.argv[2] not in ('approx','approx_iter','approx_prof','trsm','trsm_prof'): t.set_num_threads(os.cpu_count())
    kind,dev,size,seed=sys.argv[2:6]; N=int(size)
    dataset=sys.argv[6] if kind=='boot' else None
    if kind in ('approx','approx_iter','approx_prof','trsm','trsm_prof'):
        from torchoed import approximate_design
        X=2*t.rand(N,3,generator=t.Generator().manual_seed(int(seed)),dtype=t.float64)-1
        x,y,z=X.unbind(1)
        F=t.stack((t.ones(N),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
        if kind in ('trsm','trsm_prof'):
            import statistics
            F=F.to(dev); L=t.linalg.cholesky(F.mT@F/N); forms={}; kernels=[]
            calls=[lambda:t.linalg.solve_triangular(L,F.mT,upper=False).square().sum(0),lambda:t.linalg.solve_triangular(L,F.mT.contiguous(),upper=False).square().sum(0),lambda:t.linalg.solve_triangular(L.mT,F,upper=True,left=False).square().sum(1),lambda:(F@t.linalg.inv(L).mT).square().sum(1)]
            if dev=='cuda': t.cuda.reset_peak_memory_stats()
            for name,call in zip('abcd',calls[:1] if kind=='trsm_prof' else calls):
                call()
                if dev=='cuda': t.cuda.synchronize()
                seconds=[]
                if kind=='trsm_prof':
                    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) as prof:
                        start=time.perf_counter(); d=call(); t.cuda.synchronize(); seconds.append(time.perf_counter()-start)
                    events=[e for e in prof.events() if e.device_type==t.autograd.DeviceType.CUDA]
                    kernels=[dict(name=e.key,count=e.count,self_time_us=e.self_device_time_total) for e in sorted(prof.key_averages(),key=lambda e:e.self_device_time_total,reverse=True) if e.device_type==t.autograd.DeviceType.CUDA][:5]
                else:
                    for _ in range(3):
                        if dev=='cuda': t.cuda.synchronize()
                        start=time.perf_counter(); d=call()
                        if dev=='cuda': t.cuda.synchronize()
                        seconds.append(time.perf_counter()-start)
                forms[name]=dict(seconds=seconds,median=statistics.median(seconds),sum=float(d.sum()),max=float(d.max()),argmax=int(d.argmax()))
            print(json.dumps(dict(forms=forms,kernels=kernels,kernel_count=len(events) if kind=='trsm_prof' else None,threads=t.get_num_threads(),peak_gpu_bytes=t.cuda.max_memory_allocated() if dev=='cuda' else 0,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))); sys.exit(0)
        if dev=='cuda': t.cuda.synchronize(); t.cuda.reset_peak_memory_stats()
        k=int(sys.argv[6]) if kind in ('approx_iter','approx_prof') else 100000
        profile_rows=[]
        if kind=='approx_prof':
            approximate_design(F.to(dev),'D',max_iter=0)
            if dev=='cuda': t.cuda.synchronize()
            activities=[t.profiler.ProfilerActivity.CPU]+([t.profiler.ProfilerActivity.CUDA] if dev=='cuda' else [])
            with t.profiler.profile(activities=activities) as prof:
                start=time.perf_counter(); r=approximate_design(F.to(dev),'D',max_iter=k)
                if dev=='cuda': t.cuda.synchronize()
                seconds=time.perf_counter()-start
            key='self_device_time_total' if dev=='cuda' else 'self_cpu_time_total'
            for op in sorted(prof.key_averages(),key=lambda op:getattr(op,key),reverse=True)[:15]:
                profile_rows.append(dict(name=op.key,count=op.count,self_time_us=getattr(op,key),total_time_us=op.device_time_total if dev=='cuda' else op.cpu_time_total))
        if kind!='approx_prof':
            start=time.perf_counter(); r=approximate_design(F.to(dev),'D',max_iter=k)
            if dev=='cuda': t.cuda.synchronize()
            seconds=time.perf_counter()-start
        support=t.nonzero(r['weights']>0).flatten()
        print(json.dumps(dict(profile=profile_rows,k=k,converged_early=r['iterations']<k,seconds=seconds,iterations=r['iterations'],efficiency_bound=r['efficiency_bound'],value=float(r['value']),support=support.tolist(),weights=r['weights'][support].tolist(),support_size=support.numel(),threads=t.get_num_threads(),peak_gpu_bytes=t.cuda.max_memory_allocated() if dev=='cuda' else 0,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
        sys.exit(0)
    if kind=='d':
        from bench_crossover import call
        import importlib
        design=importlib.import_module('torchoed.d_optimal_design')
        original=design.k2_exchange; scan={}
        def capture(*args,**kwargs):
            result=original(*args,**kwargs)
            scan.update({key:result[key] for key in ('scanned_pairs','accepted_swaps','verification_attempts','stop_reason','certificate')})
            return result
        design.k2_exchange=capture
        if dev=='cuda': t.cuda.reset_peak_memory_stats()
        row=call(int(sys.argv[6]),N,dev)
        row.update(scan)
        row.update(threads=t.get_num_threads(),peak_gpu_bytes=t.cuda.max_memory_allocated() if dev=='cuda' else 0,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        print(json.dumps(row)); sys.exit(0)
    a=(json.loads(pathlib.Path('reports/w19-bootstrap-refs/r.json').read_text())[dataset] if kind=='boot' else json.loads(pathlib.Path('reports/w15-glmpower-rd1b/skpr.json').read_text())['attributes'])
    if dev=='cuda': t.cuda.synchronize(); t.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    X=t.tensor(a['model_matrix'],dtype=t.float64,device=dev)
    if kind=='boot':
        y=t.tensor(a['y'],dtype=t.float64,device=dev)
        kw=dict(indices=t.tensor(a['indices'],dtype=t.int64,device=dev)-1) if seed=='oracle' else dict(generator=t.Generator(device=dev).manual_seed(int(seed)))
        r=residual_bootstrap(X,y,B=N,level=.95,max_elements=X.shape[0]*N,**kw)
    else:
        beta=t.tensor(a['anticoef'],dtype=t.float64,device=dev)
        r=glm_power(X,beta,'binomial',alpha=.2,nsim=N,generator=t.Generator(device=dev).manual_seed(int(seed)),max_elements=N*(90+9))
    if dev=='cuda': t.cuda.synchronize()
    seconds=time.perf_counter()-start
    row=(dict(lower=r['lower'].tolist(),upper=r['upper'].tolist()) if kind=='boot' else dict(power=r['power'].tolist(),mc_se=r['mc_se'].tolist(),nonconverged=r['nonconverged'],separated=r['separated']))
    row.update(seconds=seconds,threads=t.get_num_threads(),peak_gpu_bytes=t.cuda.max_memory_allocated() if dev=='cuda' else 0)
    row["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    print(json.dumps(row)); sys.exit(0)
checkpoint=pathlib.Path('/content/g1-crossover.json')
if not checkpoint.exists(): checkpoint.write_text('{"status":"STARTED"}')
log=open('/content/g1-driver.log','a',buffering=1); os.dup2(log.fileno(),1); os.dup2(log.fileno(),2)
root=pathlib.Path('/content/torchoed-g1'); driver=pathlib.Path(__file__).read_bytes()
sha='96f7ed7c9e620707601d62d4fc774bfed77caaf2'
subprocess.run(['git','clone','https://github.com/JohnnyZPiggy/TorchOED.git',str(root)],check=True,capture_output=True)
subprocess.run(['git','checkout',sha],cwd=root,check=True,capture_output=True)
(root/'tools/g1_driver.py').write_bytes(driver)
import torch
saved=json.loads(checkpoint.read_text())
data=dict(status='PASS',source_sha=sha,driver_sha=os.environ['SAE_CANDIDATE_SHA'],device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),environment=dict(torch=torch.__version__,cuda=torch.version.cuda,python=sys.version),rows=saved.get('rows',[]))
data["host_ram_bytes"]=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")
start=time.monotonic()
attempt_boot_w19=[('stackloss',10000,0,'cuda',True)]+[(ds,999,'oracle',dev,False) for ds in ('stackloss','ChemReact') for dev in ('cuda','cpu')]+[(ds,B,seed,dev,False) for ds in ('stackloss','ChemReact') for B in (10000,100000,1000000) for seed in range(5) for dev in ('cuda','cpu')]
attempt_d1e6_w19=[('3',100000,0,'cuda',False),('3',100000,0,'cpu',False),('3',1000000,0,'cuda',False),('3',1000000,0,'cpu',False),('5',1000000,0,'cuda',False),('5',1000000,0,'cpu',False)]+[('3',1000000,i,'cuda',False) for i in (1,2)]
attempt_d_scaling_w19=[('3',m,0,'cuda',False) for m in (100000,200000,400000,800000)]+[('3',200000,0,'cpu',False)]+[('3',200000,i,'cuda',False) for i in range(1,5)]
attempt_approx_w21=[('approx',10000,99,'cuda',True)]+[('approx',m,seed,dev,False) for m in (10000,100000,1000000) for dev in ('cuda','cpu') for seed in range(5)]
attempt_approx_iter_w21=[('approx_iter',100000,99,'cuda',True,0)]+[('approx_iter',m,seed,dev,False,k) for m in (100000,1000000,10000000) for dev in ('cuda','cpu') for seed in range(5) for k in (0,200)]
attempt_approx_prof_w21=[('approx_iter',100000,99,'cuda',True,0)]+[('approx_iter',1000000,seed,dev,False,k) for dev in ('cuda','cpu') for seed in range(5) for k in (0,5)]+[('approx_prof',m,0,dev,False,5) for m in (100000,1000000) for dev in ('cuda','cpu')]
attempt_trsm_w21=[('trsm',100000,99,'cuda',True)]+[('trsm',m,seed,'cuda',False) for m in (100000,200000,400000,600000,800000,1000000) for seed in range(5)]+[('trsm',m,seed,'cpu',False) for m in (100000,1000000) for seed in range(5)]+[('trsm_prof',m,0,'cuda',False) for m in (100000,200000,400000)]
cells=attempt_approx_iter_w21
completed={(r.get('kind',r['dataset']),r['nsim'],r['seed'],r['method'],r['warmup'],r.get('k')) for r in data['rows'] if r['status']!='NOT_RUN'}
data['rows']=[r for r in data['rows'] if r['status']!='NOT_RUN']
for cell in cells:
    dataset,N,seed,dev,warmup=cell[:5]; k=cell[5] if len(cell)>5 else None
    if (dataset,N,seed,dev,warmup,k) in completed: continue
    remaining=3000-(time.monotonic()-start)
    row=dict(status='NOT_RUN',reason='internal wall budget exhausted')
    if remaining>0:
        try:
            r=subprocess.run([sys.executable,'-B','tools/g1_driver.py','--cell',(dataset if dataset in ('approx','approx_iter','approx_prof','trsm','trsm_prof') else 'd'),dev,str(N),str(seed),str(k) if dataset in ('approx_iter','approx_prof') else dataset],cwd=root,capture_output=True,text=True,timeout=min(300,remaining))
            row=json.loads(r.stdout) if r.returncode==0 else dict(status='ERROR',returncode=r.returncode,error=r.stderr)
        except subprocess.TimeoutExpired: row=dict(status='TIMEOUT')
    row.setdefault('status','PASS')
    row.update(kind=dataset if dataset in ('approx','approx_iter','approx_prof','trsm','trsm_prof') else 'd',k=k,dataset=dataset,nsim=N,seed=seed,method=dev,warmup=warmup)
    data['rows'].append(row)
    checkpoint.write_text(json.dumps(data,allow_nan=False)+'\n')
