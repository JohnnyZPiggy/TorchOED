# P4 replicated treatment-pool reuse (#907)
Source a10b24f067c7137cb3d0da6b93689e79e48272a2;Python3.14.6,torch2.15.0+cpu,CPUAMD64 Family 23 Model 96 Stepping 1, AuthenticAMD,one thread.
Pool codes=arange(v).repeat_interleave(b);returned treatment=id//b;frozen defaults/seeds0–4.
Fano efficiency1/E7/9 and agricolae(7,3) efficiency1 PASS1e-12.
v7,D: [(0, 'PASS', 0.9999999999999996, True), (1, 'PASS', 0.9999999999999996, True), (2, 'PASS', 0.9999999999999996, True), (3, 'PASS', 0.9999999999999996, True), (4, 'PASS', 0.9999999999999996, True)]
v9,D: [(0, 'PASS', 1.0000000000000004, True), (1, 'PASS', 1.0000000000000004, True), (2, 'PASS', 1.0000000000000004, True), (3, 'PASS', 1.0000000000000004, True), (4, 'PASS', 1.0000000000000004, True)]
v12,A: [(0, 'PASS', 0.7040906415538553, False), (1, 'PASS', 0.7040906415538553, False), (2, 'PASS', 0.7040906415538554, False), (3, 'PASS', 0.704090641553855, False), (4, 'PASS', 0.7040906415538554, False)]
v12,D: [(0, 'PASS', 0.7500000000000002, False), (1, 'PASS', 0.75, False), (2, 'PASS', 0.7499999999999998, False), (3, 'PASS', 0.7499999999999998, False), (4, 'PASS', 0.7499999999999998, False)]
v20,A: [(0, 'PASS', 0.7390885665457563, False), (1, 'PASS', 0.7390885665457563, False), (2, 'PASS', 0.7390885665457564, False), (3, 'PASS', 0.7390885665457564, False), (4, 'PASS', 0.7390885665457563, False)]
v20,D: [(0, 'PASS', 0.7650121485595278, False), (1, 'PASS', 0.7650121485595278, False), (2, 'PASS', 0.7650121485595278, False), (3, 'PASS', 0.7650121485595279, False), (4, 'PASS', 0.7650121485595279, False)]
agricolae v7,b7: efficiency0.9999999999999996,BIBDTrue
agricolae v9,b84: efficiency0.9999999999999996,BIBDTrue
Raw replications/concurrences/resolvability and per-call timings retained;no source/R/GPU/tuning.
