import json, platform, time
from pathlib import Path
import torch
from torchoed import effects_coding, optimal_design
torch.set_num_threads(1);p=Path(__file__).resolve().parent;rows=[]
def score(ids,v,b,k):
    N=torch.nn.functional.one_hot(ids,num_classes=v).reshape(b,k,v).sum(1).T.double();rep=N.sum(1);C=torch.diag(rep)-N@N.T/k
    eig=torch.linalg.eigvalsh(C)[1:];lam=b*k*(k-1)/(v*(v-1));con=N@N.T;off=~torch.eye(v,dtype=torch.bool)
    eff=float(torch.exp((eig.log().sum()-(v-1)*torch.log(C.new_tensor(lam*v/k)))/(v-1)))
    return dict(efficiency=eff,BIBD=bool((N<=1).all() and (rep==rep[0]).all() and (con[off]==lam).all()),replications=rep.tolist(),nonzero_eigenvalues=eig.tolist(),ids=ids.tolist())
fano=torch.tensor([[0,1,2],[0,3,4],[0,5,6],[1,3,5],[1,4,6],[2,3,6],[2,4,5]]).flatten();oracle=score(fano,7,7,3)
assert abs(oracle['efficiency']-1)<=1e-12 and all(abs(v-7/3)<=1e-12 for v in oracle['nonzero_eigenvalues'])
for v,b,k in [(7,7,3),(9,12,3)]:
    F=effects_coding(torch.arange(v),v)
    for seed in range(5):
        row=dict(v=v,b=b,k=k,seed=seed);tick=time.perf_counter()
        try:
            result=optimal_design(F,b*k,criterion='D',blocks=[k]*b,generator=torch.Generator().manual_seed(seed));row.update(status='PASS',**score(result['ids'],v,b,k));row['verdict']='MATCH' if row['efficiency']>=1-1e-9 else 'NO MATCH'
        except ValueError as exc:row.update(status='NOT_RUN',reason=str(exc))
        row['wall_seconds']=time.perf_counter()-tick;rows.append(row)
out=dict(source_sha='2aa2a3086c3334bfea3e3a9df1ab7966c2d63539',python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=torch.get_num_threads(),Fano_oracle=oracle,rows=rows)
(p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# P4 existing blocked API BIBD reuse check','',f"Source {out['source_sha']}; Python {out['python']}, torch {out['torch']}, CPU {out['cpu']}, one thread.",'One effects-coded treatment candidate per level, no duplicated intercept; default public blocked D calls, seeds0–4.','Fano incidence oracle: efficiency1 and six eigenvalues7/3 PASS at1e-12.']+[f"v{r['v']},b{r['b']},k{r['k']},seed{r['seed']}: {r['status']}; {r.get('reason',str(r.get('efficiency')))}" for r in rows]+['No duplicated candidate-pool workaround, source change, tuning, R or GPU. NOT_RUN is API expressibility, not a negative measured design efficiency.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n');print('Fano oracle PASS; status counts',{s:sum(r['status']==s for r in rows) for s in ['PASS','NOT_RUN']});print(rows[0])
