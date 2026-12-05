# FP32/TF32 run7 (#741): partial BLOCKED
Raw RUNNING: 4/30 returned paths, 1 interrupted RUNNING,25 NOT_RUN; no five-seed conclusion.
Library 0047dd42f2568a080030b283b0567316c8201a0f; frozen adapter 399666419e1a1675c97a4a9cd20cfe536c891f6f.
NVIDIA L4, capability8.9, TF32 hardware true; Python3.13.16,torch2.14.1+cu130,CUDA13.0,driver580.82.07;CLI0.7.4.
CPU Intel(R) Xeon(R) CPU @ 2.20GHz,threads12;fixed m100000,p10,seeds0-4,D/A;no retries/tuning.
|criterion|path|n|median search s|median warm s|min verified search bound|max final gap|median total/fp64|
|---|---|---:|---:|---:|---:|---:|---:|
|D|fp64|1|3.350238|0.000000|0.999999071415|9.29e-07|1.000000|
|D|fp32|1|0.878320|28.331054|0.999982695955|9.72e-07|8.718597|
|D|tf32|1|0.783848|28.347453|0.999879038097|9.22e-07|8.695294|
|A|fp64|1|10.903741|0.000000|0.999999129879|8.7e-07|1.000000|
|A|fp32|0|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
|A|tf32|0|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|NOT_RUN|
Ratios include search+float64 warm finish, exclude re-verification; n=1 is seed0 only. D totals are slower despite faster low-precision search.
Float64 final-target checks 4/4 PASS; incomplete A/other seeds remain unverified.
Controller WORK_EXEC_FAILED; early remote driver/readback guard stop; exit marker unavailable, log tail empty. Exact failed probe/provider cause NOT_VERIFIED.
Last successful /proc/604/cmdline readback01:34:58UTC. No final science duration; controller wall275.481s, declared deadline04:00UTC;science budget7200s.
Remote/local SHA256 acd3a5dc2b50a945a96b23d0e2bb34438b9bfcde07f424d43db52eee6871f6a2 (5399bytes);raw checkpoint unchanged.
Results AND hash-bearing runtime committed/pushed before explicit stop at 630292d5a77554376a1f317f66ec07a7fe70e8f0;git exits0/0/0,pre-stop custodyPASS.
Task CU0.00displayed/0.21conservative;December24.79/26.77;balance270.10;hard185/budget200.
Conservative charge uses full controller wall x2.73CU/hr rounded up; displayed billing may lag.
Colab runtime released: yes;fresh authenticated0sessions/0assignments/0.00CU/hr;controllers ended;no reallocation.
Next change to try: retain sanitized failed-probe diagnostics before a later authorized unchanged scientific retry.
