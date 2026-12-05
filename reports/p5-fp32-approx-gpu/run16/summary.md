# FP32/TF32 run16 (#741): BLOCKED
Raw RUNNING; counts {'PASS': 28, 'RUNNING': 1, 'NOT_RUN': 1}; float64 final-target checks 28/28; 2 incomplete,not a full five-seed result.
Library 0047dd42f2568a080030b283b0567316c8201a0f; frozen adapter 399666419e1a1675c97a4a9cd20cfe536c891f6f; no driver/library change.
NVIDIA A100-SXM4-40GB; TF32 hardware True; Python3.13.16,torch2.14.1+cu130,CUDA13.0,driver580.82.07;CLI0.7.4.
CPU Intel(R) Xeon(R) CPU @ 2.20GHz,threads12;m100000,p10,seeds0-4,D/A;one allocation,no retry/tuning.
|criterion|path|n|median search s|median warm s|min verified search bound|max final gap|median total/fp64|
|---|---|---:|---:|---:|---:|---:|---:|
|D|fp64|5|2.628564|0.000000|0.999999043015|9.57e-07|1.000000|
|D|fp32|5|0.772569|23.852267|0.999876762635|9.86e-07|8.842583|
|D|tf32|5|0.792329|23.845308|0.999717628604|9.82e-07|8.759851|
|A|fp64|5|6.496164|0.000000|0.999999006071|9.94e-07|1.000000|
|A|fp32|4|0.899768|118.244506|0.999615878008|9.98e-07|15.615361|
|A|tf32|4|0.923142|117.940076|0.999451761626|9.96e-07|15.549186|
Ratios include search+float64 warm finish,exclude re-verification; n counts completed PASS rows only.
Controller CLEANUP_FAILED/WORK_EXEC_FAILED; exit0 verified False; guard {'utc': '2026-12-05T11:57:06.141846+00:00', 'reason': 'assignment readback not exactly one'}; 40 failed-probe records retained (missing exit marker while running is expected).
Controller wall1393.679s; observed rate9.59CU/hr; UTC CLAIM deadline2026-12-05T14:00:00Z;science<=2h,task<=10CU with cleanup reserve.
Remote/local SHA256 33dba74f4dd7d662e5fcfa6aec0c2b1c326cdaf7b7318a15e33612642c9ba74b (14919bytes); raw checkpoint unchanged.
Results/hash-bearing runtime committed/pushed before explicit stop attempt at 36f4c37b0c3d7bfbab7b0493ac6647b1de379c80;assignment was already absent;git exits[0, 0, 0].
TaskCU2.72displayed/3.72conservative;December27.51/30.49;balance267.38;budget200/hard185.
Conservative charge uses full allocated-controller wall at observed rate,rounded up;displayed billing may lag.
Colab runtime released: yes;fresh authenticated0sessions/0assignments/0.00CU/hr;controller cleanup flagFalse,manual stop exit1;controllers ended;no reallocation.
Next change to try: use retained failed-probe diagnostics for a later authorized operational change;incomplete paths stay NOT_RUN.
