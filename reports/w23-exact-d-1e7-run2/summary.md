# W23 exact D scale run2 (#946): BLOCKED
Controller WORK_EXEC_FAILED before the first CPU call returned; exact transport cause and remote driver exit NOT_VERIFIED. Read-only health checks observed RemoteDisconnected and a timeout before recovery. Controller explicitly stopped the runtime.
Library b4ba51baca6b281c3fe1841b74cdd36a1308f734;adapter commit8fef3b1e27249600d4869dba4160def1c3ff8bcd.
Merged driver unchanged;Git blob04ff6c111419ff00351550177592ec50533dc436. Only four new run2 evidence files.
Tesla T4,15360MiB,driver580.82.07;Python3.13.16,torch2.14.1+cu130,CUDA13.0;CLI0.7.4;Xeon2GHz,2threads.
Frozen k5,p21,n42,D,restarts1,m1e6/1e7,seeds0–2,float64,CPU generators,seed-parity order;no warmups/repeats.
m1e6 seed0 CPU started03:41:21UTC,interrupted without a result. Remaining11calls NOT_RUN;no pooling with run1.
Shared re-scores,CPU/CUDA objective/ID checks,allocator GPU peak,per-child cumulative RSS and all medians: NOT_RUN (zero samples).
No per-cell timeout,OOM,numerical defect or speedup inferred;remote exit and final science duration NOT_VERIFIED.
Controller preserved raw RUNNING artifact;WORK_EXEC_FAILED retained. Explicit stop PASS;fresh authenticated zero readback.
Initial missing local temp-root repaired before allocation;three Windows/WSL DNS+authenticated zero checks passed before launch.
External health readbacks: RemoteDisconnected at04:24:17UTC,timeout at04:33:34;each bounded retry recovered,controller remained alive then.
H100 quota rejection;A100/L4 Service Unavailable;T4 allocated once. No reallocation after controller ended.
Fixed max_elements2**30,science21540s allowed21600s,per-child7200s,48CUtask;absolute deadline12:00UTC;ended early.
Task CU1.14displayed/1.31conservative;December10.27/11.36;balance284.62CU;hard185/budget200.
Conservative cost includes entire controller-launch-to-post-release at1.32CU/hr;displayed delta may settle later.
Colab runtime released: yes;authenticated0sessions/0assignments/0.00CU/hr.
Next change to try: Architect review repeated transport interruption before dispatching another bounded run;no performance inference.
