import csv, json, platform, time
from pathlib import Path
import torch
from torchoed import residual_bootstrap
from torchoed_studio.server import handle
p = Path(__file__).resolve().parent; start = time.perf_counter(); torch.set_num_threads(1)
def read(name): return json.loads((p/name).read_text(encoding='utf-8-sig'))
def write(name, value): (p/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
def rows(name):
    with (p/name).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
data = {k: rows(k+'.csv') for k in ('ToothGrowth', 'PlantGrowth', 'cars')}
assert [len(v) for v in data.values()] == [60, 30, 50]
with (p/'indices.csv').open(newline='') as f: idx = torch.tensor([[int(v) for v in row] for row in csv.reader(f)])
assert idx.shape == (50, 999) and bool(((idx >= 1) & (idx <= 50)).all())
rt, ref = read('runtime.json'), read('r.json')
pins = dict(line.split() for line in (p.parents[1]/'tools/r_packages.txt').read_text().splitlines() if line.strip())
versions_ok = '4.5.2' in rt['R_version'] and bool(rt['r_sessionInfo']) and all(rt['packages'].get(k) == v for k, v in pins.items())
if 'torchoed' not in rt:
    ours = {}
    for name, file, factors, response, model in (
        ('H52', 'ToothGrowth', [dict(name='supp', levels=['OJ', 'VC']), dict(name='dose', levels=[.5, 1., 2.])], 'len', 'interaction'),
        ('H53', 'PlantGrowth', [dict(name='group', levels=['ctrl', 'trt1', 'trt2'])], 'weight', 'linear')):
        if 'error' in ref[name] or not versions_ok: continue
        try:
            body = dict(handle('/api/import', dict(csv=(p/(file+'.csv')).read_text(), factors=factors, response=response)), factors=factors, model=model)
            fit = handle('/api/fit', body)
            ours[name] = dict(coef=fit['coef'], se=fit['se'], terms=fit['terms'], anova=fit['anova']) if name == 'H52' else [handle('/api/profile', dict(body, point=[g], level=.95))['prediction'] for g in ('ctrl', 'trt1', 'trt2')]
        except (ValueError, KeyError, TypeError, RuntimeError) as error: ours[name] = dict(error=str(error))
    if 'error' not in ref['H54'] and versions_ok:
        c = data['cars']; X = torch.tensor([[1, float(v['speed'])] for v in c], dtype=torch.float64); y = torch.tensor([float(v['dist']) for v in c], dtype=torch.float64)
        try:
            boot = residual_bootstrap(X, y, indices=idx-1)
            ours['H54'] = {k: boot[k].tolist() for k in ('lower', 'upper')}
        except (ValueError, RuntimeError) as error: ours['H54'] = dict(error=str(error))
    rt.update(torchoed=ours, python=platform.python_version(), torch=torch.__version__, threads=torch.get_num_threads(), wall_seconds_torchoed=time.perf_counter()-start)
    write('runtime.json', rt)
ours = rt['torchoed']; cases = {}
for name in ('H52', 'H53', 'H54'):
    r, a = ref[name], ours.get(name, {}); tol = 1e-10 if name == 'H54' else 1e-8
    if not versions_ok or 'error' in r or (isinstance(a, dict) and 'error' in a):
        cases[name] = dict(verdict='NOT_RUN', reference=r, torchoed=a, error=r.get('error', a.get('error', 'Reference versions not recorded at required pins'))); continue
    if name == 'H52':
        actual = dict(coef=a['coef'], se=a['se'], **{'anova.f': a['anova']['f'], 'anova.p': a['anova']['p']})
        expected = dict(coef=r['coef'], se=r['se'], **{'anova.f': r['anova']['f'], 'anova.p': r['anova']['p']})
    elif name == 'H53':
        actual = {f'{g}.{k}': v[k] for g, v in zip(r['groups'], a) for k in ('fit', 'se', 'ci', 'pi')}
        expected = {f'{g}.{k}': ([r['confidence']['fit'][i][0]] if k == 'fit' else [r['confidence']['se.fit'][i]] if k == 'se' else [r['confidence']['fit'][i][1:]] if k == 'ci' else [r['prediction'][i][1:]]) for i, g in enumerate(r['groups']) for k in ('fit', 'se', 'ci', 'pi')}
    else: actual, expected = a, {k: r[k] for k in ('lower', 'upper')}
    differences, shapes = {}, {}
    for key in expected:
        x, y = [torch.tensor(v, dtype=torch.float64).reshape(-1) for v in (actual[key], expected[key])]
        if x.shape != y.shape: shapes[key] = dict(torchoed_count=x.numel(), reference_count=y.numel()); continue
        differences[key] = float(((x-y).abs()/y.abs().clamp_min(1e-300)).max())
    worst = next(iter(shapes)) if shapes else max(differences, key=differences.get)
    cases[name] = dict(verdict='NO MATCH' if shapes or max(differences.values()) > tol else 'MATCH', tolerance=tol, torchoed=actual, reference=expected, relative=differences, shape_mismatches=shapes, max_relative=None if shapes else max(differences.values()), worst_quantity=worst)
    if name == 'H52': cases[name].update(studio_terms=a['terms'], R_columns=r['columns'], studio_anova=a['anova'], R_anova=r['anova'])
write('results.json', dict(run_id=rt['run_id'], source_sha=rt['source_sha'], library_sha='66633d17c72aef6af2ba7e48ff9b9dafef35444b', versions=dict(R=rt['R_version'], Python=rt['python'], torch=rt['torch']), checks=dict(rows='PASS: 60/30/50', indices='PASS: 50x999 in 1..50', reference_versions='PASS' if versions_ok else 'FAIL'), cases=cases))
print({k: v['verdict'] for k, v in cases.items()}, 'seconds', time.perf_counter()-start)
