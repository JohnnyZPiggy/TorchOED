# CPU maximin certificate cost (#910)
PARTIAL:34PASS,8TIMEOUT,12NOT_RUN;wall6622.659817s;start2026-12-03T18:00:00.178468+00:00.
Librarya10b24f067c7137cb3d0da6b93689e79e48272a2;executed driverc49e94e9a0758e8001b2f4f26864ce02da225de9.
Python3.14.6,torch2.15.0+cpu,CPUAMD64 Family 23 Model 96 Stepping 1, AuthenticAMD,one thread.
Frozen logisticK2/8/32,m100/1000/10000,seeds0–2,uniform,D/Adefaults;600s budget per(K,m,criterion) cell.
Only local timing job18:00–19:50UTC;call timer excludes setup,dense scoring and child startup;whole command includes overhead.
All162 completed Dscenario dense slogdet checks PASS at rtol1e-12;no optimizer/GPU/tuning.
Medians below use completed calls only;sample count shown. Missing cells exhausted600s without a completed sample.
K2,m100,D: median4.092401800s,n=3
K2,m100,A: median3.654142900s,n=3
K2,m1000,D: median44.164743800s,n=3
K2,m1000,A: median75.136375500s,n=3
K2,m10000,D: median59.519721700s,n=3
K2,m10000,A: median155.516952500s,n=3
K8,m100,D: median17.005137300s,n=3
K8,m100,A: median53.625807000s,n=3
K8,m1000,D: median235.755456250s,n=2
K8,m1000,A: median311.202491100s,n=1
K8,m10000,D: median350.717807200s,n=1
K32,m100,D: median36.280864300s,n=3
K32,m100,A: median133.638736600s,n=3
Raw bounds,versions and timeout/NOT_RUN reasons retained;partial medians are not three-seed medians.
All task processes exited;no numerical rerun or local validation job overlapped this timing.
