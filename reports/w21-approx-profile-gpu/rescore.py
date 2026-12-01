"""Independent CPU float64 dense rescore; no TorchOED imports."""
import json, pathlib, statistics, sys
import torch
root=pathlib.Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_text()); checks=[]; pairs=[]; devices={}
for r in data['rows']:
    if r['status']!='PASS' or r['k']!=5 or r['nsim']!=1000000: continue
    m,seed=r['nsim'],r['seed']
    X=2*torch.rand(m,3,generator=torch.Generator().manual_seed(seed),dtype=torch.float64)-1
    x,y,z=X.unbind(1); F=torch.stack((torch.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
    S=F[r['support']]; w=torch.tensor(r['weights'],dtype=torch.float64); M=S.T@(w[:,None]*S)
    value=float(torch.linalg.slogdet(M).logabsdet)
    beta=float(10/(F*torch.linalg.solve(M,F.T).T).sum(1).max())
    errors=[abs(value-r['value'])/max(abs(value),abs(r['value'])),abs(beta-r['efficiency_bound'])/max(abs(beta),abs(r['efficiency_bound']))]
    checks.append(dict(kind=r['kind'],seed=seed,device=r['method'],value=value,beta=beta,relative_errors=errors,status='PASS' if max(errors)<=1e-9 else 'FAIL'))
good={(r['seed'],r['method'],r['k']):r for r in data['rows'] if r['status']=='PASS' and not r['warmup'] and r['kind']=='approx_iter'}
stats=lambda v:dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v)) if v else None
for dev in ('cpu','cuda'):
    setup=[]; times=[]
    for seed in range(5):
        a,b=good.get((seed,dev,0)),good.get((seed,dev,5))
        if a: setup.append(a['seconds'])
        if a and b and b['iterations']>0: times.append(dict(seed=seed,seconds=(b['seconds']-a['seconds'])/b['iterations']))
    devices[dev]=dict(setup=stats(setup),per_iteration=stats([r['seconds'] for r in times]),seeds=times)
for seed in range(5):
    a,b=good.get((seed,'cpu',5)),good.get((seed,'cuda',5))
    pairs.append(dict(seed=seed,status='OBSERVED' if a and b else 'NOT_RUN',iterations_cpu=a['iterations'] if a else None,iterations_cuda=b['iterations'] if b else None,absolute_logdet_difference=abs(a['value']-b['value']) if a and b else None))
cpu,cuda=devices['cpu']['per_iteration'],devices['cuda']['per_iteration']
prior=json.loads((root.parent/'w21-approx-iter-gpu/rescore.json').read_text())['timing'][0]['devices']
same_model='L4' in data['device_observed']['torch']['name']
scaling={dev:dict(status='OBSERVED' if same_model and devices[dev]['per_iteration'] else 'NOT_RUN',reason='comparison requires same L4 GPU model; CPU host may differ',ratio=devices[dev]['per_iteration']['median']/prior[dev]['per_iteration']['median'] if same_model and devices[dev]['per_iteration'] else None) for dev in devices}
report=dict(environment=dict(torch=torch.__version__,python=sys.version,threads=torch.get_num_threads(),device='cpu',dtype='float64'),checks=checks,pairs=pairs,devices=devices,cpu_cuda_ratio=cpu['median']/cuda['median'] if cpu and cuda else None,scaling_vs_698=scaling,counts={s:sum(r['status']==s for r in checks) for s in ('PASS','FAIL')})
(root/'rescore.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report['counts']))
assert not report['counts']['FAIL'], 'dense rescore failed'
