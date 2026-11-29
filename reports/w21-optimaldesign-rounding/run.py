import csv, itertools, json, math, platform, sys, time
from fractions import Fraction as Q
from pathlib import Path
p = Path(__file__).resolve().parent; start = time.perf_counter()
cases = [('R1',[Q(1,3)]*3,[3,4,5,10]), ('R2',[Q(1,4),Q(1,2),Q(1,4)],[3,4,5,10]), ('R3',[Q(1,7),Q(2,7),Q(4,7)],[3,5,8,20]), ('R4',[Q(1,20),Q(3,20),Q(6,20),Q(10,20)],[4,6,9,25]), ('R5',[Q(0),Q(1,6),Q(0),Q(1,3),Q(1,2)],[3,4,7,11])]
if '--freeze' in sys.argv:
    with (p/'weights.csv').open('x', newline='', encoding='utf-8') as out:
        writer = csv.writer(out); writer.writerow(['id','n','weights'])
        for name,w,ns in cases:
            for n in ns: writer.writerow([name,n,'['+', '.join(repr(float(v)) for v in w)+']'])
    sys.exit()
ref = json.loads((p/'r.json').read_text()); rows = []; checks = []
for row in ref['rows']:
    name,n = row['id'],row['n']; w = next(w for key,w,ns in cases if key == name); s = [i for i,v in enumerate(w) if v]
    c = [math.ceil((n-Q(len(s),2))*v) for v in w]
    while sum(c) < n: c[min(s, key=lambda i: c[i]/w[i])] += 1
    while sum(c) > n: c[max(s, key=lambda i: (c[i]-1)/w[i])] -= 1
    def epsilon(counts): return min(Q(counts[i],n)/w[i] for i in s)
    best = Q(0)
    for cuts in itertools.combinations(range(n+len(s)-1),len(s)-1):
        edges = (-1,*cuts,n+len(s)-1); counts = [0]*len(w)
        for j,i in enumerate(s): counts[i] = edges[j+1]-edges[j]-1
        best = max(best,epsilon(counts))
    data = dict(id=name,n=n,rule_counts=c,rule_epsilon=str(epsilon(c)),brute_force_epsilon=str(best),fraction_check='PASS' if epsilon(c)==best else 'FAIL',R_call=row['call'])
    if row['status'] == 'NOT_RUN': data.update(status='NOT_RUN',error=row['error'],R_counts=None,R_epsilon=None,counts_equal=None)
    else:
        rc = row['result']['w.round']; er = epsilon(rc); ok = sum(rc)==n and all((v>0)==(w[i]>0) for i,v in enumerate(rc)) and er==best
        checks.append(ok); data.update(R_counts=rc,R_epsilon=str(er),counts_equal=rc==c,status='PASS' if ok else 'FAIL')
    rows.append(data)
result = dict(run_id=ref['run_id'],R=ref['R'],OptimalDesign=ref['OptimalDesign'],Python=platform.python_version(),rows=rows,passed=sum(checks),failed=len(checks)-sum(checks),not_run=20-len(checks))
(p/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
print(f'{sum(checks)} PASS {len(checks)-sum(checks)} FAIL {20-len(checks)} NOT_RUN; wall {time.perf_counter()-start:.6f}s')
