import itertools, json, platform, time
from pathlib import Path
import torch
from torchoed import effects_coding, optimal_design
torch.set_num_threads(1);p=Path(__file__).resolve().parent;rows=[]
def bibd_score(ids,v,b,k):
    N=torch.nn.functional.one_hot(ids,num_classes=v).reshape(b,k,v).sum(1).T.double();rep=N.sum(1);C=torch.diag(rep)-N@N.T/k
    eig=torch.linalg.eigvalsh(C)[1:];lam=b*k*(k-1)/(v*(v-1));con=N@N.T;off=~torch.eye(v,dtype=torch.bool)
    eff=float(torch.exp((eig.log().sum()-(v-1)*torch.log(C.new_tensor(lam*v/k)))/(v-1)))
    return dict(efficiency=eff,BIBD=bool((N<=1).all() and (rep==rep[0]).all() and (con[off]==lam).all()),replications=rep.tolist(),nonzero_eigenvalues=eig.tolist(),ids=ids.tolist())
def alpha_score(ids,v,b,k,r):
    N=torch.nn.functional.one_hot(ids,num_classes=v).reshape(b,k,v).sum(1).T.double();rep=N.sum(1);C=torch.diag(rep)-N@N.T/k
    mu=torch.linalg.eigvalsh(C)[1:]/rep.mean();con=N@N.T;off=~torch.eye(v,dtype=torch.bool)
    resolvable=any(bool((N[:,list(group)].sum(1)==1).all() and (N[:,[i for i in range(b) if i not in group]].sum(1)==1).all()) for group in itertools.combinations(range(b),b//r)) if r==2 else None
    return dict(E=float((v-1)/(1/mu).sum()),canonical_efficiency_factors=mu.tolist(),replications=rep.tolist(),min_pair_concurrence=float(con[off].min()),max_pair_concurrence=float(con[off].max()),all_replications_r=bool((rep==r).all()),resolvable=resolvable,ids=ids.tolist())
fano=torch.tensor([[0,1,2],[0,3,4],[0,5,6],[1,3,5],[1,4,6],[2,3,6],[2,4,5]]).flatten()
assert abs(bibd_score(fano,7,7,3)['efficiency']-1)<=1e-12
assert abs(alpha_score(fano,7,7,3,3)['E']-7/9)<=1e-12
for v,b,k in [(7,7,3),(9,12,3)]:
    book=json.loads((p.parent/'p4-agricolae-ref'/f'bib_{v}_{k}.json').read_text(encoding='utf-8'))['book']
    b=len(book)//k;book=sorted(book,key=lambda r:int(r['block']));ids=torch.tensor([int(r[f'seq_len(v)'])-1 for r in book]);r=bibd_score(ids,v,b,k)
    rows.append(dict(provider='agricolae',v=v,b=b,k=k,status='PASS',**r))
assert abs(rows[0]['efficiency']-1)<=1e-12
for v,b,k,r,criteria in [(7,7,3,None,['D']),(9,12,3,None,['D']),(12,6,4,2,['A','D']),(20,8,5,2,['A','D'])]:
    F=effects_coding(torch.arange(v).repeat_interleave(b),v)
    for criterion in criteria:
        for seed in range(5):
            row=dict(provider='TorchOED',v=v,b=b,k=k,r=r,criterion=criterion,seed=seed);tick=time.perf_counter()
            try:
                result=optimal_design(F,b*k,criterion=criterion,blocks=[k]*b,generator=torch.Generator().manual_seed(seed));ids=result['ids']//b
                row.update(status='PASS',**(bibd_score(ids,v,b,k) if r is None else alpha_score(ids,v,b,k,r)))
                if r is None:row['verdict']='MATCH' if row['efficiency']>=1-1e-9 else 'NO MATCH'
            except ValueError as exc:row.update(status='NOT_RUN',reason=str(exc))
            row['wall_seconds']=time.perf_counter()-tick;rows.append(row);print({k:row.get(k) for k in ['v','criterion','seed','status','efficiency','E','wall_seconds']},flush=True)
out=dict(source_sha='a10b24f067c7137cb3d0da6b93689e79e48272a2',python=platform.python_version(),torch=torch.__version__,cpu=platform.processor(),threads=1,Fano_oracles='efficiency1 and E7/9 PASS1e-12',rows=rows)
(p/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
lines=['# P4 replicated treatment-pool reuse (#907)',f"Source {out['source_sha']};Python{out['python']},torch{out['torch']},CPU{out['cpu']},one thread.",'Pool codes=arange(v).repeat_interleave(b);returned treatment=id//b;frozen defaults/seeds0–4.','Fano efficiency1/E7/9 and agricolae(7,3) efficiency1 PASS1e-12.']
for v,c in [(7,'D'),(9,'D'),(12,'A'),(12,'D'),(20,'A'),(20,'D')]:
    r=[x for x in rows if x['provider']=='TorchOED' and x['v']==v and x['criterion']==c];lines.append(f"v{v},{c}: "+str([(x['seed'],x['status'],x.get('efficiency',x.get('E')),x.get('BIBD',x.get('resolvable'))) for x in r]))
lines += [f"agricolae v{x['v']},b{x['b']}: efficiency{x['efficiency']},BIBD{x['BIBD']}" for x in rows[:2]]+['Raw replications/concurrences/resolvability and per-call timings retained;no source/R/GPU/tuning.']
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
