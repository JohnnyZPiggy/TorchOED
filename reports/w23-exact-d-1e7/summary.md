# W23 exact D scale (#946): BLOCKED
Controller ended after authenticated usage failed during a transient WSL DNS-resolution failure; no completed scientific result. Runtime explicitly stopped after connectivity recovered.
Library b4ba51baca6b281c3fe1841b74cdd36a1308f734; executed adapter e0caf1a5854b6821dcc5e2c9c68cd75b32a9962a.
Tesla T4 (15360 MiB), driver580.82.07; Python3.13.16,torch2.14.1+cu130,CUDA13.0;Colab CLI0.7.4.
Frozen k5,p21,n42,D,restarts1,m1e6/1e7,seeds0–2,float64,CPU generators,seed-parity device order;one call/path,no warmups/repeats.
Fixed max_elements2**30 admits requested210million-element input;no search/tolerance/tile/restart changes.
m1e6 seed0 CPU started00:56:34UTC and was interrupted without a result. Remaining11calls NOT_RUN.
Shared re-scores,CPU/CUDA objective/ID checks,memory measurements and all medians: NOT_RUN (zero completed samples).
No timeout/OOM/numerical defect is inferred from the incomplete call. Remote driver exit and final science duration NOT_VERIFIED.
Raw RUNNING checkpoints and original WORK_EXEC_FAILED/CLEANUP_FAILED controller record retained in runtime.json.
GPU peak protocol uses PyTorch allocator peak;RSS is fresh-child cumulative process peak,not VRAM. Neither returned here.
H100 quota rejection;A100/L4 Service Unavailable;T4 allocated once. No retry allocation/scientific rerun.
After DNS recovered: downloaded latest checkpoint,explicitly stopped session,authenticated zero sessions/assignments and0.00CU/hr.
Task CU2.23displayed/2.39conservative;December9.13/10.05;balance285.76CU;hard185/budget200.
Conservative cost includes entire controller-launch-to-post-release elapsed at1.32CU/hr;displayed delta may settle later.
Colab runtime released: yes. Deadline07:30UTC;ended early on controller loss under #374.
Next change to try: Architect scope a separate run after stable authenticated connectivity;do not infer performance from this interruption.
