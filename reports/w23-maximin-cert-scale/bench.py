"""Frozen #910 CPU certificate curve; each cell has a600s total budget."""
import datetime,json,os,pathlib,platform,statistics,subprocess,sys,time
os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
if '--cell' in sys.argv:
    import torch
    from torchoed import maximin_certificate
    torch.set_num_threads(1);K,m,seed=map(int,sys.argv[2:5]);c=sys.argv[5]
    gen=torch.Generator().manual_seed(seed);a=torch.randn(K,generator=gen,dtype=torch.float64);b=.5+torch.rand(K,generator=gen,dtype=torch.float64);x=torch.linspace(-3,3,m,dtype=torch.float64)
    z=torch.sigmoid(a[:,None]+b[:,None]*x);F=(z*(1-z)).sqrt()[:,:,None]*torch.stack((torch.ones_like(x),x),-1);w=F.new_full((m,),1/m)
    tick=time.perf_counter();r=maximin_certificate(F,w,c);seconds=time.perf_counter()-tick
    checks=[]
    if c=='D':
        for X,v in zip(F,r['scenario_values']):
            dense=torch.linalg.slogdet(X.T@(w[:,None]*X)).logabsdet;checks.append(dict(value=float(v),dense=float(dense),difference=float(v-dense),status='PASS' if torch.isclose(v,dense,rtol=1e-12,atol=0) else 'FAIL'))
    print(json.dumps(dict(status='PASS' if all(q['status']=='PASS' for q in checks) else 'FAIL',seconds=seconds,worst_efficiency_lower=r['worst_efficiency_lower'],ratio_bound=r['ratio_bound'],D_dense_checks=checks,python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=torch.get_num_threads()),allow_nan=False));sys.exit(0)
p=pathlib.Path(__file__).resolve().parent;start=time.perf_counter();rows=[];halt=False
out=dict(source_sha='a10b24f067c7137cb3d0da6b93689e79e48272a2',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),isolation='No other local timing job in18UTC hour;oneCPU thread;remote CI only.',rows=rows)
for K in [2,8,32]:
    for m in [100,1000,10000]:
        for c in ['D','A']:
            cell_start=time.monotonic();expired=False
            for seed in range(3):
                row=dict(K=K,m=m,criterion=c,seed=seed,status='NOT_RUN')
                if halt or expired:row['reason']='prior failed required check' if halt else '600s cell budget exhausted'
                else:
                    try:
                        run=subprocess.run([sys.executable,__file__,'--cell',str(K),str(m),str(seed),c],capture_output=True,text=True,timeout=max(.001,600-(time.monotonic()-cell_start)))
                        if run.returncode:row.update(status='BLOCKED',reason=run.stderr);halt=True
                        else:row.update(json.loads(run.stdout));halt=row['status']=='FAIL'
                    except subprocess.TimeoutExpired:row.update(status='TIMEOUT',reason='600s cell budget exhausted');expired=True
                rows.append(row);out['wall_seconds']=time.perf_counter()-start
                (p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n');print({k:row.get(k) for k in ['K','m','criterion','seed','status','seconds']},flush=True)
out['medians']=[dict(K=K,m=m,criterion=c,seconds=statistics.median(r['seconds'] for r in rows if (r['K'],r['m'],r['criterion'],r['status'])==(K,m,c,'PASS'))) for K in [2,8,32] for m in [100,1000,10000] for c in ['D','A'] if any((r['K'],r['m'],r['criterion'],r['status'])==(K,m,c,'PASS') for r in rows)]
out['status']='BLOCKED' if halt else 'PASS' if all(r['status']=='PASS' for r in rows) else 'PARTIAL';out['wall_seconds']=time.perf_counter()-start
(p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# CPU maximin certificate cost (#910)',f"Source{out['source_sha']};started{out['started_utc']};wall{out['wall_seconds']:.6f}s;status{out['status']}.",'Frozen logistic scenarios,K2/8/32,m100/1000/10000,seeds0–2,uniform weights,D/Adefaults.','One thread,no other local timing job in18UTC hour;call times exclude setup,dense scoring and process startup.','Raw environment,worst-efficiency/ratio and everyDdensevalue check retained;no optimizer/GPU/tuning.']+[f"K{x['K']},m{x['m']},{x['criterion']}: median{x['seconds']:.9f}s" for x in out['medians']]+[f"Completed{sum(r['status']=='PASS' for r in rows)}/54;Ddense checks"+('PASS' if all(q['status']=='PASS' for r in rows for q in r.get('D_dense_checks',[])) else 'FAIL')+'.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
