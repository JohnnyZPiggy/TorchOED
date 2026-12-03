# W23 exact CPU/CUDA frozen comparison (#879)
ScienceBLOCKED;sourcea10b24f067c7137cb3d0da6b93689e79e48272a2;resume adapterffaf306c55806d75fa9c9a9d3615fe7ccbf57839.
Observed device{'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}};environment{'python': '3.13.16', 'torch': '2.14.1+cu130', 'cuda': '13.0', 'threads': 2, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz'};CLI0.7.4.
Original adapter c54602124960d1ca30b279d8762bbbece696e2f0 produced CPU U1000/A and the retained CUDA-generator mismatch;previous runtime/error/cleanup preserved.
Resume uses a fresh CPU generator(seed0) for every path;old CPU U1000/A retained exactly,never rerun. All other rows carry resume adapterSHA.
Frozen U:k5,p21,n42,one restart,m1000/10000/100000,A/I;S:B4/S4,3^4,degree2,n24,10restarts,D/A/I,hard=C[:,0].long().
Float64,alternating CPU/CUDA order,transfers included,synchronized,no warmup or completed-path rerun. Non-adapter errors are per-cell;other frozen calls continue.
First pair spans allocations:timing ratio NOT_RUN,not comparable. Other ratios use only the new same host. Shared CPU exact_information scorer;B4 block centering,S4 V=I+ZZ.T whitening.
| Case | m | Criterion | CPU seconds/status | CUDA seconds/status | CPU/CUDA | objective check |
|---|---:|---|---|---|---|---|
|U|1000|A|9.343801406999972|BLOCKED|NOT_RUN|NOT_RUN|
|U|1000|I|28.795061532999966|BLOCKED|NOT_RUN|NOT_RUN|
|U|10000|A|835.153695922|BLOCKED|NOT_RUN|NOT_RUN|
|U|10000|I|500.4245338380001|BLOCKED|NOT_RUN|NOT_RUN|
|U|100000|A|BLOCKED|NOT_RUN|NOT_RUN|NOT_RUN|
|U|100000|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|B4|81|D|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|B4|81|A|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|B4|81|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|S4|81|D|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|S4|81|A|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|S4|81|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
PathsPASS4/24 (new3 plus retained1);shared re-scores4/4PASS;W12 CPU reproduction NOT_RUN (no structured CPU result).
U m1000 A cuda: ValueError: ids and F must have the same device
U m1000 I cuda: ValueError: ids and F must have the same device
U m10000 A cuda: ValueError: ids and F must have the same device
U m10000 I cuda: ValueError: ids and F must have the same device
U m100000 A cpu: TimeoutError: first of7200s pair/18000s science budget reached
Science8567.2778249s;controller elapsed9240.282518307s (conservative accounting duration);deadline2026-12-04 02:15UTC;bounds5hscience/2hpair/40CUtask.
ResumeCU3.08displayed/3.39conservative;task total3.08/3.42;December6.90/7.66,hard185/budget200;balance287.99CU.
Colab runtime released: yes;authenticated0assignments,0.00CU/hr;explicit stop recorded.
Raw objectives,floors,ids,memory,exceptions,shared-score and W12 differences retained as-is;no src/test changes,tuning or host pooling.
First bound:CPU U100000/A hit its7200s pair cap;15remaining paths NOT_RUN. No GPU timing/floor/peak-memory result or completed CPU/CUDA pair is claimed.
Controller retained FAIL/WORK_EXEC_FAILED,CLI work TIMEOUT(-1),while remote driver exit0 and complete BLOCKED artifact were recovered;exact CLI timeout cause NOT_VERIFIED. No numerical rerun.
Next change to try: Architect reviews the measured remaining device errors and scopes any source fix separately;do not rerun completed paths.
