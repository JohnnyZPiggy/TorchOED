"""CPU float64 dense rescoring and the frozen k=0/200 timing differences."""
import json, pathlib, statistics, sys
import torch
root=pathlib.Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_text(encoding='utf-8')); checks=[]; pairs=[]; timing=[]
for host in data['hosts']:
    good={(r['nsim'],r['seed'],r['method'],r['k']):r for r in host['rows'] if r['status']=='PASS' and not r['warmup']}
    for r in host['rows']:
        if r['status']!='PASS': continue
        m,seed=r['nsim'],r['seed']; row=dict(m=m,seed=seed,device=r['method'],k=r['k'],warmup=r['warmup'])
        if m>1000000:
            checks.append(dict(**row,status='NOT_RUN',reason='optional 10^7 dense rescore not run')); continue
        X=2*torch.rand(m,3,generator=torch.Generator().manual_seed(seed),dtype=torch.float64)-1
        x,y,z=X.unbind(1); F=torch.stack((torch.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
        S=F[r['support']]; w=torch.tensor(r['weights'],dtype=torch.float64); M=S.T@(w[:,None]*S)
        value=float(torch.linalg.slogdet(M).logabsdet); beta=float(10/(F*torch.linalg.solve(M,F.T).T).sum(1).max())
        errors=[abs(value-r['value'])/max(abs(value),abs(r['value'])),abs(beta-r['efficiency_bound'])/max(abs(beta),abs(r['efficiency_bound']))]
        checks.append(dict(**row,value=value,beta=beta,relative_errors=errors,status='PASS' if max(errors)<=1e-9 else 'FAIL'))
    for m in (100000,1000000,10000000):
        devices={}
        for dev in ('cpu','cuda'):
            t0=[]; per_iteration=[]
            for seed in range(5):
                a,b=good.get((m,seed,dev,0)),good.get((m,seed,dev,200))
                if a: t0.append(a['seconds'])
                if a and b and b['iterations']>0: per_iteration.append(dict(seed=seed,seconds=(b['seconds']-a['seconds'])/b['iterations'],iterations=b['iterations']))
            stats=lambda v:dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v)) if v else None
            devices[dev]=dict(setup=stats(t0),per_iteration=stats([r['seconds'] for r in per_iteration]),seeds=per_iteration)
        cpu,cuda=devices['cpu']['per_iteration'],devices['cuda']['per_iteration']
        timing.append(dict(m=m,devices=devices,speedup=cpu['median']/cuda['median'] if cpu and cuda else None))
        for seed in range(5):
            for k in (0,200):
                a,b=good.get((m,seed,'cpu',k)),good.get((m,seed,'cuda',k))
                pairs.append(dict(m=m,seed=seed,k=k,status='OBSERVED' if a and b else 'NOT_RUN',iterations_cpu=a['iterations'] if a else None,iterations_cuda=b['iterations'] if b else None,absolute_logdet_difference=abs(a['value']-b['value']) if a and b else None))
report=dict(environment=dict(torch=torch.__version__,python=sys.version,threads=torch.get_num_threads(),device='cpu',dtype='float64'),checks=checks,pairs=pairs,timing=timing,counts={s:sum(r['status']==s for r in checks) for s in ('PASS','FAIL','NOT_RUN')})
(root/'rescore.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8'); print(json.dumps(report['counts']))
