"""Freeze the Architect grid once; reproduce deterministic R tail comparisons."""
import csv, json, math, pathlib, sys, time
import torch
from torchoed.analysis import _f_survival, _t_survival
root=pathlib.Path(__file__).resolve().parent; start=time.monotonic()
if '--freeze' in sys.argv:
    rows=[('F',a,b,x) for a in (1,2,3,5,7,10,29,100) for b in (1,2,3,5,8,17,40,100,1000,10000) for x in (1e-6,.01,.3,1,2.5,10,100,1e4,1e8,1e12,1e20,1e40)]+[('t',1,b,x) for b in (.5,1,1.5,2,3,7.25,30,300) for x in (1e-3,.5,1,2,5,10,100,1e4,1e8)]
    with (root/'grid.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(('family','d1','d2','value')); w.writerows((k,repr(float(a)),repr(float(b)),repr(float(x))) for k,a,b,x in rows)
    print('F=960; t=72; total=1032'); sys.exit(0)
with (root/'grid.csv').open(encoding='utf-8') as f: grid=[dict(family=r['family'],d1=float(r['d1']),d2=float(r['d2']),value=float(r['value'])) for r in csv.DictReader(f)]
logs=list(map(float,json.loads((root/'r.json').read_text(encoding='utf-8')))); runtime=json.loads((root/'runtime.json').read_text(encoding='utf-8')); values={}
for family,a,b in dict.fromkeys((r['family'],r['d1'],r['d2']) for r in grid):
    ids=[i for i,r in enumerate(grid) if (r['family'],r['d1'],r['d2'])==(family,a,b)]; x=torch.tensor([grid[i]['value'] for i in ids],dtype=torch.float64)
    v=_f_survival(x,a,b) if family=='F' else _t_survival(x,torch.tensor(b,dtype=torch.float64))
    values.update(zip(ids,v.tolist()))
rows=[]; bands={}
for i,g in enumerate(grid):
    total=g['d1']+g['d2']; limit=1e-12 if total<=200 else 1e-10 if total<=10000 else None
    band=('F df<=200' if total<=200 else 'F 200<df<=10000' if total<=10000 else 'F df>10000') if g['family']=='F' else 't nu='+repr(g['d2'])
    skipped=logs[i]<math.log(1e-290); ref=math.exp(logs[i]) if not skipped else None; rel=abs(values[i]-ref)/ref if ref is not None else None
    row=dict(**g,torch_survival=values[i],r_log_survival=logs[i],relative_error=rel,status='SKIPPED_UNDERFLOW' if skipped else 'OBSERVED_NO_CLAIM' if limit is None else 'WITHIN_CLAIM' if rel<=limit else 'OUTSIDE_CLAIM'); rows.append(row)
    stats=bands.setdefault(band,dict(points=0,within_claim=0,skipped=0,claim=limit,worst=None)); stats['points']+=1; stats['skipped']+=skipped; stats['within_claim']+=row['status']=='WITHIN_CLAIM'
    if rel is not None and (stats['worst'] is None or rel>stats['worst']['relative_error']): stats['worst']=row
spot=next(r for r in rows if r['family']=='F' and r['d1']==r['d2']==1 and r['value']==1e12); closed=2/math.pi*math.atan(1/math.sqrt(1e12)); spot_error=abs(spot['torch_survival']-closed)/closed
result=dict(source_sha=runtime['source_sha'],run_id=runtime['run_id'],versions=dict(R=runtime['R_version'],Python=sys.version,torch=torch.__version__),bands=bands,spot=dict(closed_form=closed,torch_survival=spot['torch_survival'],relative_error=spot_error),rows=rows)
(root/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
lines=['# §154 F/t survival vs R (#712)','','Frozen 960 F points + 72 t points; one R dispatch. R log tails are committed unchanged; points below log(1e-290) are SKIPPED_UNDERFLOW. Claims: relative 1e-12 at total df<=200, 1e-10 at total df<=10000; larger df reported without a claim. No held-out cases or tuning.','',f"Run {runtime['run_id']}; source {runtime['source_sha']}; versions {result['versions']}.",'','| band | points | within claim | skipped | worst relative | location |','|---|---|---|---|---|---|']
for name,s in bands.items():
    worst=s['worst']; lines.append(f"| {name} | {s['points']} | {s['within_claim']} | {s['skipped']} | {worst['relative_error'] if worst else None} | {str({k:worst[k] for k in ('d1','d2','value')}) if worst else None} |")
lines+=['',f'Spot: d1=d2=1, f=1e12; closed=(2/pi)*atan(1/sqrt(f))={closed}; TorchOED={spot["torch_survival"]}; relative error={spot_error}.','','Reproduce: python reports/w21-ftail-r/run.py. Byte identity and measured Python wall time are recorded in the final-SHA handoff; results and this summary exclude nondeterministic timing. Runtime.json and sessionInfo.txt are the unmodified R workflow artifact records.']
(root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('Python wall seconds',time.monotonic()-start); print(json.dumps(bands))
