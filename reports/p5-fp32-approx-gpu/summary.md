# P5 FP32/TF32 approximate search (#741)
ScienceBLOCKED;rawdriverRUNNING;17/30returned paths;all certificates from float64 approximate_design.
Library0047dd42f2568a080030b283b0567316c8201a0f;executed adapterda6874f639cd276082821a74a48416eecb3596cf.
Environment{'python': '3.13.16', 'torch': '2.14.1+cu130', 'cuda': '13.0', 'threads': 2, 'cpu': 'Intel(R) Xeon(R) CPU @ 2.00GHz'};device{'nvidia_smi': [{'name': 'Tesla T4', 'memory_total_mib': 15360, 'driver_version': '580.82.07'}], 'torch': {'status': 'AVAILABLE', 'version': '2.14.1+cu130', 'cuda': '13.0', 'name': 'Tesla T4', 'capability': [7, 5]}};CLI0.7.4.
TF32 hardware:False;no TF32 hardware. T4 runs both flags as required.
Frozen m100000,p10,seeds0–4,D/A;fp64 then2000-step fp32 then2000-step tf32;no retries/tuning.
FP32/TF32 loops are search heuristics only;reported search bounds and warm-finish bounds are reverified float64.
|criterion|path|n|median search s|median warm s|min verified bound|max final gap|median total/fp64|
|---|---|---:|---:|---:|---:|---:|---:|
|D|fp64|3|3.928683|0.000000|0.999999043015|9.57e-07|1.0|
|D|fp32|3|0.893285|32.117439|0.999876762033|9.95e-07|8.40249117522578|
|D|tf32|3|0.874398|32.792899|0.999876762033|9.95e-07|8.569614099293691|
|A|fp64|3|14.209799|0.000000|0.999999006405|9.94e-07|1.0|
|A|fp32|3|0.895882|197.632172|0.999690680786|9.97e-07|13.971207653691973|
|A|tf32|2|0.891330|194.318909|0.999690680786|9.97e-07|15.745318838113732|
Ratios include search+warm finish and exclude re-verification;raw per-problem timings/bounds/iterations/memory/errors are in results.json.
Allocator peak includes live persistent inputs/prior buffers after per-path reset;not device/context memory.
Raw RUNNING checkpoint preserved unchanged:17returned paths,1interrupted RUNNING path,12NOT_RUN;no final remote exit/duration.
Custody failure:assumed C:Git path missing;repaired to verified D:Git2.56.0. Pre-stop push failed;artifact retained and pushed after release.
Runtime disappeared before independent stop (session not found);exact disappearance cause NOT_VERIFIED. Authenticated zero readback confirmed.
Float64 final-target checks:17/17PASS;max_iter returns are not silently certified.
Remote/local SHA256 equal:1e376c0a7df7f6d3747e28bbfa9e85b7b69698c58b1af771a667afc1a07d996f;results committed/pushed atc12767856320218ee30ee84ff5aae482c28ca4a3 AFTER runtime disappearance;required pre-stop push NOT_DONE.
Final science duration NOT_VERIFIED;deadline20:00UTC;≤7200s science/cell and20CUtask.
Task CU0.47displayed/0.60conservative;December24.79/26.56;balance270.10;hard185/budget200.
Colab runtime released: yes;authenticated0assignments,0.00CU/hr.
Next change to try: use verified Git executable discovery for custody in a separately STARTed run; review ratios before any heuristic change.
