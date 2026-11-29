import csv, json, platform, time
from pathlib import Path
import torch
from torchoed_studio.server import handle
p = Path(__file__).resolve().parent; start = time.perf_counter(); torch.set_num_threads(1)
def read(name): return json.loads((p/name).read_text(encoding='utf-8-sig'))
def write(name, value): (p/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
data = {}
for file in ('chickwts', 'OrchardSprays'):
    with (p/(file+'.csv')).open(encoding='utf-8-sig', newline='') as f: data[file] = list(csv.DictReader(f))
assert [len(v) for v in data.values()] == [71, 64]
assert len({r['feed'] for r in data['chickwts']}) == 6
assert all(len({r[k] for r in data['OrchardSprays']}) == 8 for k in ('rowpos', 'colpos', 'treatment'))
rt, ref = read('runtime.json'), read('r.json')
pins = dict(line.split() for line in (p.parents[1]/'tools/r_packages.txt').read_text().splitlines() if line.strip())
versions_ok = '4.5.2' in rt['R_version'] and bool((p/'sessionInfo.txt').read_text()) and all(rt['packages'].get(k) == v for k, v in pins.items())
if 'torchoed' not in rt:
    ours = {}
    for name, file, keys, response in (('H55', 'chickwts', ('feed',), 'weight'), ('H56', 'OrchardSprays', ('rowpos', 'colpos', 'treatment'), 'decrease')):
        if 'error' in ref[name] or not versions_ok: continue
        factors = [dict(name=k, levels=sorted({r[k] for r in data[file]})) for k in keys]
        try:
            body = dict(handle('/api/import', dict(csv=(p/(file+'.csv')).read_text(), factors=factors, response=response)), factors=factors, model='linear')
            fit = handle('/api/fit', body)
            ours[name] = {k: fit[k] for k in ('coef', 'se', 'terms', 'anova')}
        except (ValueError, KeyError, TypeError, RuntimeError) as error: ours[name] = dict(error=str(error))
    rt.update(torchoed=ours, python=platform.python_version(), torch=torch.__version__, threads=torch.get_num_threads(), wall_seconds_torchoed=time.perf_counter()-start)
    write('runtime.json', rt)
cases = {}
for name in ('H55', 'H56'):
    r, a = ref[name], rt['torchoed'].get(name, {})
    if not versions_ok or 'error' in r or 'error' in a:
        cases[name] = dict(verdict='NOT_RUN', reference=r, torchoed=a, error=r.get('error', a.get('error', 'Reference versions not recorded at required pins'))); continue
    actual = dict(coef=a['coef'], se=a['se'], **{'anova.f': a['anova']['f'], 'anova.p': a['anova']['p']})
    expected = dict(coef=r['coef'], se=r['se'], **{'anova.f': r['anova']['f'], 'anova.p': r['anova']['p']})
    differences, shapes = {}, {}
    for key in expected:
        x, y = [torch.tensor(v, dtype=torch.float64).reshape(-1) for v in (actual[key], expected[key])]
        if x.shape != y.shape: shapes[key] = dict(torchoed_count=x.numel(), reference_count=y.numel()); continue
        differences[key] = float(((x-y).abs()/y.abs().clamp_min(1e-300)).max())
    worst = next(iter(shapes)) if shapes else max(differences, key=differences.get)
    cases[name] = dict(verdict='NO MATCH' if shapes or max(differences.values()) > 1e-8 else 'MATCH', tolerance=1e-8, torchoed=actual, reference=expected, relative=differences, shape_mismatches=shapes, max_relative=None if shapes else max(differences.values()), worst_quantity=worst, studio_terms=a['terms'], R_columns=r['columns'], studio_anova=a['anova'], R_anova=r['anova'])
write('results.json', dict(run_id=rt['run_id'], source_sha=rt['source_sha'], library_sha='ec4788ee88291628a2434190783427e4e2f0183f', versions=dict(R=rt['R_version'], Python=rt['python'], torch=rt['torch']), checks=dict(rows='PASS: 71/64', levels='PASS: 6; 8/8/8', reference_versions='PASS' if versions_ok else 'FAIL'), cases=cases))
print({k: v['verdict'] for k, v in cases.items()}, 'seconds', time.perf_counter()-start)
