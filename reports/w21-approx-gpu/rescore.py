"""CPU float64 dense rescore of frozen support weights; run from repository root."""
import json, math, pathlib, statistics, sys
import torch
root=pathlib.Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_text(encoding='utf-8')); checks=[]; pairs=[]; times=[]
for host in data['hosts']:
    good={}
    for r in host['rows']:
        if r['status']!='PASS': continue
        m,seed=r['nsim'],r['seed']
        X=2*torch.rand(m,3,generator=torch.Generator().manual_seed(seed),dtype=torch.float64)-1
        x,y,z=X.unbind(1)
        F=torch.stack((torch.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
        S=F[r['support']]; w=torch.tensor(r['weights'],dtype=torch.float64)
        M=S.T@(w[:,None]*S)
        value=float(torch.linalg.slogdet(M).logabsdet)
        beta=float(10/(F*torch.linalg.solve(M,F.T).T).sum(1).max())
        errors=[abs(value-r['value'])/max(abs(value),abs(r['value'])),abs(beta-r['efficiency_bound'])/max(abs(beta),abs(r['efficiency_bound']))]
        checks.append(dict(host=host['host'],m=m,seed=seed,device=r['method'],warmup=r['warmup'],value=value,beta=beta,relative_errors=errors,status='PASS' if max(errors)<=1e-9 else 'FAIL'))
        if not r['warmup']:good[m,seed,r['method']]=(value,beta)
    for m in (10000,100000,1000000):
        durations={dev:[r['seconds'] for r in host['rows'] if r['status']=='PASS' and not r['warmup'] and r['nsim']==m and r['method']==dev] for dev in ('cpu','cuda')}
        stats={dev:dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v)) for dev,v in durations.items() if v}
        times.append(dict(host=host['host'],m=m,devices=stats,speedup=stats['cpu']['median']/stats['cuda']['median'] if len(stats)==2 else None))
        for seed in range(5):
            cpu,cuda=good.get((m,seed,'cpu')),good.get((m,seed,'cuda'))
            eff=math.exp((cpu[0]-cuda[0])/10) if cpu and cuda else None
            status=('PASS' if min(cpu[1],cuda[1])>=1-1e-9 and 1-1e-9-1e-12<=eff<=1/(1-1e-9)+1e-12 else 'FAIL') if eff is not None else 'NOT_RUN'
            pairs.append(dict(host=host['host'],m=m,seed=seed,efficiency=eff,status=status))
for timing in times:
    timing['median_ratio']=timing.pop('speedup')
    timing['certified_pairs']=sum(p['status']=='PASS' for p in pairs if p['host']==timing['host'] and p['m']==timing['m'])
    timing['speedup']=timing['median_ratio'] if timing['certified_pairs']==5 else None
report=dict(environment=dict(torch=torch.__version__,python=sys.version,threads=torch.get_num_threads(),device="cpu",dtype="float64"),checks=checks,pairs=pairs,timing=times,counts={group:{s:sum(r['status']==s for r in rows) for s in ('PASS','FAIL','NOT_RUN')} for group,rows in (('dense',checks),('pairs',pairs))})
(root/'rescore.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report['counts']))
