# W23 large-prior shared D CPU/CUDA curve (#865)

Science PASS: 20/20calls,10/10fresh CPU/CUDA comparisons PASS at rtol=atol1e-10.
Accepted source fc545c87995495374ea394ee9f4dd1ee4edeee5d; checkout fc545c87995495374ea394ee9f4dd1ee4edeee5d; executed adapter 94480b3a1f4a4158ef0ee4b16f9207d5166223f8.
Observed device {'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}}; environment {'python': '3.13.16', 'torch': '2.14.1+cu130', 'cuda': '13.0', 'threads': 1, 'interop_threads': 1, 'OMP': '1', 'MKL': '1', 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz'}.
Prior H100 request: backend rejected accelerator,quota/entitlement unavailable;NOT_RUN,0CU,retained.
This run one pass A100→L4→T4: A100/L4 Service Unavailable;first successful allocation T4. No stronger GPU/new-device-type success claimed.
N1024,p2,batch256,m10000/100000,seeds0–4,uniform weights,max_iter50,tol1e-9;one call/path,alternating order,no warm-up/repeats. Identical CPU-generated features copied to CUDA.
Timers exclude generation/transfer/shared dense CPU scoring;CUDA synchronized around public calls. Same-host medians only,not pooled with prior hosts.

| m | N | CPU median s | CUDA median s | median paired CPU/CUDA |
|---:|---:|---:|---:|---:|
| 10000 |1024| 21.422028|22.008265|0.963927|
| 100000 |1024| 238.297822|220.253980|1.079187|

Max absolute CPU/CUDA fresh errors {'value': 0.0, 'bound': 0.0}; returned-vs-fresh maxima value6.21725e-15,bound9.99201e-16.
Iterations [50]; fresh finite-surrogate bounds0.911241366104–0.931359368965; capped results as-is,no convergence,true-prior or MC confidence claim.
Weights all nonnegative=True,max|sum−1|=4.44089e-16.
Raw setup/transfer/scoring/load/memory retained. GPU allocator peak-minus-live precall allocation is incremental memory;process RSS is cumulative peak,not per-call or CUDA memory.
Science2633.640s;allocated controller2828.681s;deadline19:00UTC. Allowed science7200s/allocation7200s/task30CU;work6900s/alarm6880s reserve cleanup.
Observed rate1.32CU/hr;task displayed0.90/conservative1.04CU;December displayed3.82/conservative4.24CU,hard185/budget200;balance291.07CU.
Colab runtime released: yes;authenticated0assignments,0.00CU/hr,zero sessions;explicit stop recorded.
Local clone HEAD failure repaired before allocation via verified task-owned D: Linux checkout outside Dropbox;existing controller unchanged apart from approved run IDs/bounds/device order.
Controller statusPASS,errorNone,driver_exit0;transport/exit evidence preserved without rerunning science.
Next change to try: review this frozen large-prior result;new GPU-type evidence needs a distinct scoped decision,no automatic completed-case rerun.
