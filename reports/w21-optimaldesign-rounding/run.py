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
