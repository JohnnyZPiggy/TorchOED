# W23 exact CPU/CUDA frozen comparison (#879)
Status BLOCKED;source a10b24f067c7137cb3d0da6b93689e79e48272a2;adapter c54602124960d1ca30b279d8762bbbece696e2f0.
Device {'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}};environment {'python': '3.13.16', 'torch': '2.14.1+cu130', 'cuda': '13.0', 'threads': 2, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz'};ColabCLI0.7.4.
Frozen U:k5,p21,n42,one restart,m1000/10000/100000,A/I;S:B4/S4,3^4,degree2,n24,10restarts,D/A/I,hard=C[:,0].long().
Seed0,float64,oneCPU/oneCUDA per pair,alternating order,transfers included,synchronized,no warmup/repeat.
One shared CPU exact_information scorer;B4 block centering,S4 independent V=I+ZZ.T whitening;I uses matched moment.
| Case | m | Criterion | CPU seconds/status | CUDA seconds/status | CPU/CUDA | comparison |
|---|---:|---|---|---|---|---|
|U|1000|A|9.343801406999972|BLOCKED|NOT_RUN|NOT_RUN|
|U|1000|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|U|10000|A|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|U|10000|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|U|100000|A|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|U|100000|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|B4|81|D|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|B4|81|A|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|B4|81|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|S4|81|D|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|S4|81|A|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|S4|81|I|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
Actual error: RuntimeError: Expected a 'cpu' device type for generator but found 'cuda'
Raw objectives,floors,ids,peakGPUmemory,exactexceptions,shared-score and W12 differences retained;NOT_RUN rows never inferred as success.
Science11.97523976299999s;allocated63.32935202899998s;bounds science5h,pair2h,task40CU;deadline23:00UTC.
TaskCU displayed0.00/conservative0.03;December3.82/4.27,hard185/budget200;balance291.07CU.
Colab runtime released: yes;authenticated0assignments,0.00CU/hr;explicit stop in controller record.
The first CUDA U call supplied a CUDA generator;historical #442 used a CPU generator. This is an adapter device-choice failure,not proof the solver cannot run CUDA. W12 reproduction and all CPU/CUDA comparisons remain NOT_RUN.
Next change to try: Architect-scoped CUDA-only resume using the API CPU generator for U;preserve the completed CPU call and do not rerun it.
