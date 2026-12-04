# W23 exact GPU run2 (#986): BLOCKED
Original controller lost transport;existing remote driver recovered and verified alive,then replacement monitor could not verify /proc liveness and explicitly stopped runtime. Exact remote state at failed liveness read NOT_VERIFIED.
Library d48270774fb54d556665f2ccdbd65c16115dd534;adapter94b8f5766632498879b420c7e25aabfff6fd4ccd.
Driver64lines;only5specified changes from blobd1c186a76021deaba99b91ecc6aa248eaa9d9cc7;frozen definitions/scoring/tolerances.
T4,15360MiB,driver580.82.07;Python3.13.16,torch2.14.1+cu130,CUDA13.0;CLI0.7.4;Xeon2GHz,2threads.
10CPU returns PASS;10CUDA exceptions;U1e5/A CPU interrupted;remaining3paths NOT_RUN. No pooling with #879.
Shared CPU rescoring10/10PASS,maxabsdiff3.56e-15;W12 CPU reproduction6/6PASS,maxabsdiff3.56e-15.
All completed CPU/CUDA comparisons and paired ratios NOT_RUN;IDs equality NOT_RUN;no GPU speedup claim.
|case|criterion|CPU seconds/status (singleton median n)|CUDA status|
|---|---|---|---|
|B4/81|D|2.006829 (1)|BLOCKED|
|B4/81|A|4.344101 (1)|BLOCKED|
|B4/81|I|3.498542 (1)|BLOCKED|
|S4/81|D|4.143983 (1)|BLOCKED|
|S4/81|A|3.742622 (1)|BLOCKED|
|S4/81|I|5.025570 (1)|BLOCKED|
|U/1000|A|10.413298 (1)|BLOCKED|
|U/1000|I|28.445142 (1)|BLOCKED|
|U/10000|A|886.304381 (1)|BLOCKED|
|U/10000|I|530.392633 (1)|BLOCKED|
|U/100000|A|BLOCKED (0)|NOT_RUN|
|U/100000|I|NOT_RUN (0)|NOT_RUN|
Structured CUDA6exceptions:existing CPU-only blocked/split-plot guards.
Unstructured CUDA4exceptions:_linear_removal_tiles line346,upper-positions-1,CPU/CUDA mismatch after #975 ID fix.
Verbatim exceptions in results.json;no source fix or numerical relaxation performed.
GPU allocator memory results NOT_RUN;CPU zeros mean CPU path. RSS absent from frozen driver.
Three DNS/authenticated prechecks passed. H100 quota;A100/L4 unavailable;T4 allocated once.
Original controller cleanup failed;remote PID1303 verified alive06:07:20 through06:11:29UTC;read-only replacement monitor preserved original bounds.
Probe execution queued;read-only /proc downloads established liveness. Later liveness could not be verified;stop PASS06:12:26UTC.
Remote final exit/science duration NOT_VERIFIED. No science retry,reallocation or budget reset.
Task CU0.76displayed/0.91conservative;December11.03/12.27;balance283.86CU;hard185/budget200.
Colab runtime released: yes;fresh authenticated0sessions/0assignments/0.00CU/hr.
Next change to try: Architect scope deeper _linear_removal_tiles device fix and review transport liveness failures before another GPU run.
