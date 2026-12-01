"""Independent CPU float64 trace identity and dense-solve oracle for #705."""
import json, pathlib, statistics, sys
import torch
root=pathlib.Path(__file__).resolve().parent; data=json.loads((root/'results.json').read_text()); checks=[]; references={}; table=[]
for row in data['rows']:
    if row['status']!='PASS': continue
    m,seed=row['nsim'],row['seed']
    if seed==0 and m not in references:
        X=2*torch.rand(m,3,generator=torch.Generator().manual_seed(seed),dtype=torch.float64)-1
        x,y,z=X.unbind(1); F=torch.stack((torch.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
        M=F.T@F/m; d=(F*torch.linalg.solve(M,F.T).T).sum(1)
        references[m]=d
    for form,values in row['forms'].items():
        error=abs(values['sum']-m*10)/(m*10); check=dict(kind=row['kind'],m=m,seed=seed,device=row['method'],form=form,sum_relative_error=error)
        good=error<=1e-9
        if seed==0:
            d=references[m]; maximum=float(d.max()); expected=int(d.argmax())
            relative=abs(values['max']-maximum)/abs(maximum); tied=abs(float(d[values['argmax']])-maximum)/abs(maximum)<=1e-12
            check.update(dense_max=maximum,dense_argmax=expected,max_relative_error=relative,argmax_matches_or_tied=tied)
            good=good and relative<=1e-9 and tied
        checks.append(dict(**check,status='PASS' if good else 'FAIL'))
for dev in ('cuda','cpu'):
    for m in sorted({r['nsim'] for r in data['rows'] if r['kind']=='trsm' and r['method']==dev and not r['warmup']}):
        for form in 'abcd':
            v=[r['forms'][form]['median'] for r in data['rows'] if r['kind']=='trsm' and r['method']==dev and r['nsim']==m and not r['warmup'] and r['status']=='PASS']
            table.append(dict(device=dev,m=m,form=form,n=len(v),median=statistics.median(v) if v else None,min=min(v) if v else None,max=max(v) if v else None))
lookup={(r['device'],r['m'],r['form']):r['median'] for r in table}
ratios=[dict(device=dev,form=f,ratio=lookup.get((dev,1000000,f))/lookup[(dev,100000,f)] if lookup.get((dev,1000000,f)) is not None and lookup.get((dev,100000,f)) else None) for dev in ('cuda','cpu') for f in 'abcd']
comparison=[dict(m=m,form=f,cuda_cpu=lookup.get(('cuda',m,f))/lookup[('cpu',m,f)] if lookup.get(('cuda',m,f)) is not None and lookup.get(('cpu',m,f)) else None) for m in (100000,1000000) for f in 'abcd']
threshold=next((r['m'] for r in table if r['device']=='cuda' and r['form']=='a' and r['median'] is not None and r['median']/r['m']>10*lookup[('cuda',100000,'a')]/100000),None)
last=[r for r in table if r['device']=='cuda' and r['m']==1000000 and r['median'] is not None]
report=dict(environment=dict(torch=torch.__version__,python=sys.version,threads=torch.get_num_threads(),dtype='float64',device='cpu'),checks=checks,counts={s:sum(c['status']==s for c in checks) for s in ('PASS','FAIL')},table=table,scaling=ratios,cuda_cpu=comparison,threshold_m=threshold,fastest_cuda_1e6=min(last,key=lambda r:r['median'])['form'] if last else None)
(root/'rescore.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report['counts']));assert not report['counts']['FAIL']
