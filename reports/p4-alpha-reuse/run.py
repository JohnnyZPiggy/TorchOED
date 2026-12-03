import itertools, json, platform, time
from pathlib import Path
import torch
from torchoed import effects_coding, optimal_design
torch.set_num_threads(1);p=Path(__file__).resolve().parent;rows=[]
def score(ids,v,b,k,r):
    N=torch.nn.functional.one_hot(ids,num_classes=v).reshape(b,k,v).sum(1).T.double();rep=N.sum(1);C=torch.diag(rep)-N@N.T/k
    mu=torch.linalg.eigvalsh(C)[1:]/rep.mean();con=N@N.T;off=~torch.eye(v,dtype=torch.bool)
    resolvable=any(bool((N[:,list(group)].sum(1)==1).all() and (N[:,[i for i in range(b) if i not in group]].sum(1)==1).all()) for group in itertools.combinations(range(b),b//r)) if r==2 else None
    return dict(E=float((v-1)/(1/mu).sum()),canonical_efficiency_factors=mu.tolist(),replications=rep.tolist(),min_pair_concurrence=float(con[off].min()),max_pair_concurrence=float(con[off].max()),all_replications_r=bool((rep==r).all()),resolvable=resolvable,ids=ids.tolist())
fano=torch.tensor([[0,1,2],[0,3,4],[0,5,6],[1,3,5],[1,4,6],[2,3,6],[2,4,5]]).flatten();oracle=score(fano,7,7,3,3)
assert abs(oracle['E']-7/9)<=1e-12
for v,k,r in [(12,4,2),(20,5,2)]:
    b=v*r//k;F=effects_coding(torch.arange(v),v)
    for criterion in ['A','D']:
        for seed in range(5):
            row=dict(v=v,b=b,k=k,r=r,criterion=criterion,seed=seed);tick=time.perf_counter()
            try:
                result=optimal_design(F,v*r,criterion=criterion,blocks=[k]*b,generator=torch.Generator().manual_seed(seed));row.update(status='PASS',**score(result['ids'],v,b,k,r))
            except ValueError as exc:row.update(status='NOT_RUN',reason=str(exc),E=None,resolvable=None)
            row['wall_seconds']=time.perf_counter()-tick;rows.append(row)
out=dict(source_sha='2aa2a3086c3334bfea3e3a9df1ab7966c2d63539',python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=torch.get_num_threads(),Fano_oracle=oracle,rows=rows)
(p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# P4 blocked API alpha-size reuse check','',f"Source {out['source_sha']}; Python {out['python']},torch {out['torch']},CPU {out['cpu']},one thread.",'Fano oracle E=7/9 PASS at1e-12. Frozen(v,k,r)=(12,4,2)/(20,5,2);default A then D,seeds0–4.']
for v,k,r in [(12,4,2),(20,5,2)]:
    for c in ['A','D']:
        selected=[x for x in rows if x['v']==v and x['criterion']==c];lines.append(f"v{v},k{k},r{r},{c}: "+str([(x['seed'],x['status'],x.get('E')) for x in selected])+'. '+selected[0].get('reason',''))
lines+=['m12<n24 and m20<n40: no repeated-treatment design returned; E/replications/resolvability remain NOT_RUN,not measured failures.','No duplicated candidate pool,source/R/GPU change,new constructor or tuning.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n');print('Fano7/9 PASS; NOT_RUN rows',sum(r['status']=='NOT_RUN' for r in rows));print(rows[0])
