# G1 crossover — partial same-host D and C3 evidence

## First partial session (archived)
Issue #442. Measured source `fe35940ad57d7d6a7f2d5aa80315001b84f16af9`; pinned SAE `4129001fffcb336f5203e4b0d6765d7a0ea3150c`. Protocol/commands in runtime.json; raw downloaded artifact preserved inside results.json with its external size/SHA-256.
Observed NVIDIA A100-SXM4-40GB (40960 MiB), driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0; CPU calls used all 12 threads. Local preflight PASS. H100 allocation failed (25.7823 s); A100 transport PASS (102.6364 s), scientific task incomplete.

| k | m | TorchOED CPU | TorchOED CUDA | PyDOE | objective / floor / peak GPU memory |
|---|---|---|---|---|---|
| 3, 5, 7 | 10³–10⁶ | NOT_CAPTURED | NOT_CAPTURED | NOT_RUN | NOT_RUN |

Largest m reached: CPU / CUDA / PyDOE — none (no saved search designs). No measured cell establishes where GPU wins.

| C3 binomial nsim | CPU seconds | CPU powers (intercept, a, b) | nonconverged / separated | CUDA |
|---|---|---|---|---|
| 10000 | 0.431767538999992 | 0.9928, 0.8816, 0.8747 | 0 / 72 | ERROR |
| 100000 | 3.8576299780000056 | 0.99324, 0.88468, 0.87845 | 0 / 676 | ERROR |

C3 design, coefficients and alpha are the committed RD1b skpr.json attributes. Float64, generator seed 0 per call; CPU powers and both fit counts reproduce exactly locally (2 PASS, 0 FAIL). CPU/CUDA power agreement NOT_RUN; CUDA warmup and both timed calls failed validation, with full verbatim tracebacks in results.json.
The downloaded artifact ends before the first D row. Local reproduction identifies `dict(status='PASS', **child)` raising duplicate-keyword TypeError when successful bench_crossover output already includes status. This is an inferred remote stop cause; the remote parent traceback was not retained. Transport PASS is not science PASS.
Final driver removes the duplicate keyword and uses X.device explicitly for the GLM generator; these repairs were not GPU-tested. The measured source above predates them. No second successful session or rerun of completed CPU timings. No src/tests changes, tuning or speedup claim.
Required search objective rescoring and CPU/CUDA objective agreement NOT_RUN (zero saved search designs). C3 CPU exact reproduction PASS; C3 CPU/CUDA statistical agreement NOT_RUN. CI is linked in the PR handoff.
Cleanup PASS on all four attempts: stop/readback exit 0, assignments 0 → 0; final fresh usage 0 assignments, balance 149.19 CU. Displayed spend 0.00 CU (provider precision), below 25 CU. No L4/T4 fallback.
Routine repair attempt at source `5872652ff19dbd22defc598fed5d364c883d3b63`: preflight PASS, H100 ALLOCATION_FAILED (25.3255 s), A100 ALLOCATION_FAILED (57.1151 s). No second session was created; cleanup confirmed for both. Final driver is 56 lines.
The original retry plan was superseded by the Architect 2026-11-21 00:19:38 UTC ruling; the authorized continuation is recorded below.

## Night 1 final session (Architect-authorized continuation)
Measured source `de10cf1277c3b14fd7ad12e407141889f9ec365c`; A100-SXM4-40GB, 40 GiB, driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0; all 12 CPU threads. One timed call/cell after warm-up; float64, seed 0; synchronized CUDA stops, transfers included. Previous sessions above and their raw records are preserved.
Controller ended WORK_EXEC_FAILED (exec TIMEOUT); no final artifact was downloaded. This section uses only the last saved progress snapshot (file mtime 2026-11-21 03:19:09 UTC). The uncaptured tail until cleanup is NOT_CAPTURED, not an inferred failure or an unexecuted cell; NOT_CAPTURED means no result in this snapshot, without inferring whether the uncaptured tail attempted that cell. Raw snapshot bytes are preserved in results.json with external size/SHA-256.

| k | m | criterion | CPU seconds; objective; floor; peak GPU | CUDA seconds; objective; floor; peak GPU | fastest finished PyDOE (D only) |
|---|---|---|---|---|---|
| 3 | 1000 | D | 0.622947s; 20.009800061; 0.9722818445351031; 0 B | 1.74037s; 20.009800061; 0.9722818445351031; 60034560 B | fedorov ERROR, modified_fedorov ERROR, detmax ERROR |
| 5 | 1000 | D | 0.773627s; 52.3255678124; 0.9804275960797818; 0 B | 3.13702s; 52.3255678124; 0.9804275960797818; 134221312 B | fedorov ERROR, modified_fedorov ERROR, detmax ERROR |
| 5 | 1000 | A | 2.03314s; -2.51082312766; 0.9322530096215513; 0 B | ERROR | N/A |
| 5 | 1000 | I | 7.93212s; -0.330663993074; 0.9422175849514767; 0 B | ERROR | N/A |
| 7 | 1000 | D | 1.00402s; 102.240771662; 0.9712539566694275; 0 B | 1.72193s; 102.240771662; 0.9712539566694275; 190806528 B | fedorov ERROR, modified_fedorov ERROR, detmax ERROR |
| 3 | 10000 | D | 2.67166s; 21.2843521477; 0.9723462460858318; 0 B | 3.48706s; 21.2843521477; 0.9723462460858318; 393345024 B | fedorov ERROR, modified_fedorov ERROR, detmax ERROR |
| 5 | 10000 | D | 11.2823s; 56.8345659879; 0.9759982962346848; 0 B | 6.76831s; 56.8345659879; 0.9759982962346848; 582968320 B | fedorov TIMEOUT, modified_fedorov ERROR, detmax ERROR |
| 5 | 10000 | A | TIMEOUT | ERROR | N/A |
| 5 | 10000 | I | TIMEOUT | ERROR | N/A |
| 7 | 10000 | D | 6.21896s; 111.254981411; 0.9606112988011765; 0 B | 10.4344s; 111.254981411; 0.9606112988011765; 29826560 B | fedorov ERROR, modified_fedorov ERROR, detmax ERROR |
| 3 | 100000 | D | 143.181s; 21.7469493476; 0.973302014325836; 0 B | 29.1345s; 21.7469493476; 0.973302014325836; 566349824 B | fedorov TIMEOUT, modified_fedorov ERROR, detmax ERROR |
| 5 | 100000 | D | NOT_CAPTURED | NOT_CAPTURED | NOT_RUN: outside frozen PyDOE cells |
| 5 | 100000 | A | NOT_CAPTURED | NOT_CAPTURED | N/A |
| 5 | 100000 | I | NOT_CAPTURED | NOT_CAPTURED | N/A |
| 7 | 100000 | D | NOT_CAPTURED | NOT_CAPTURED | NOT_RUN: outside frozen PyDOE cells |
| 3 | 1000000 | D | NOT_CAPTURED | NOT_CAPTURED | NOT_RUN: outside frozen PyDOE cells |
| 5 | 1000000 | D | NOT_CAPTURED | NOT_CAPTURED | NOT_RUN: outside frozen PyDOE cells |
| 5 | 1000000 | A | NOT_CAPTURED | NOT_CAPTURED | N/A |
| 5 | 1000000 | I | NOT_CAPTURED | NOT_CAPTURED | N/A |
| 7 | 1000000 | D | NOT_CAPTURED | NOT_CAPTURED | NOT_RUN: outside frozen PyDOE cells |

| C3 nsim | CPU s | CUDA s | CPU/CUDA power vectors | nonconverged CPU/CUDA; separated CPU/CUDA | 4 combined MC SE |
|---|---|---|---|---|---|
| 10000 | 0.343351468 | 0.370266754 | [0.9928, 0.8816, 0.8747] / [0.9929, 0.8842000000000001, 0.8781] | 0/0; 72/71 | [True, True, True] |
| 100000 | 5.30053746 | 0.421676493 | [0.99324, 0.88468, 0.87845] / [0.9928100000000001, 0.88314, 0.8780100000000001] | 0/0; 676/719 | [True, True, True] |
Largest m reached, cpu: 100000.
Largest m reached, cuda: 100000.
Largest m reached, fedorov: none.
Largest m reached, modified_fedorov: none.
Largest m reached, detmax: none.
GPU search wins only in these measured pairs: D k=5 m=10000 (1.67x); D k=3 m=100000 (4.91x). C3 nsim=100000 CUDA/CPU timing is shown above; single-call timings are not a general speed guarantee.
Local checks: 21 PASS, 0 FAIL (saved search objectives at 1e-9 relative and C3 CPU powers/counts exact). Search pair and C3 statistical agreement is recorded separately, as-is, in results.json.
CUDA A/I failed on CPU/CUDA tensor-device mismatches inside pair-move scoring; PyDOE 1.6.0 cells failed because scipy.linalg.inv rejects assume_a, or reached the per-cell timeout. Cell timeouts remain recorded. No tuning, source workaround, extra allocation or re-timing; errors are not objective mismatches. Scientific DoD remains partial where methods fail. This session uses the accepted X.device workaround, so it does not independently test the #510 library fix.
All six allocation attempts have confirmed cleanup; final fresh usage 0 assignments, 133.84 CU; cumulative displayed spend 15.35 CU (25 CU cap). CI and final-SHA handoff linked on PR #509. Next: Architect disposition; no further night-1 allocation.

## Night 2 (2026-11-22 CET): allocation blocked
Driver `f97ed86b5eb46656cb32b7eb098a5187063d89ad`; library source pinned to `d869c1a394e03219eca40256c9c78f1f552bdc96` but not measured. Local PyDOE 1.6.0 / SciPy 1.18.1 import and `inspect.signature(scipy.linalg.inv)` confirm assume_a support. Driver compilation PASS.
Preflight PASS; H100 ALLOCATION_FAILED (23.9305 s), then A100 ALLOCATION_FAILED (53.8765 s). No session created and no science cells run or re-timed. New objective rescoring, CPU/CUDA agreement and #510 GPU confirmation NOT_RUN; historical evidence above is unchanged.
Both attempts: cleanup PASS, assignments 0; final fresh readback 133.84 CU, night-2 spend 0.00 CU; cumulative spend 15.35/25 CU from original 149.19 CU, 9.65 CU remain.
Work timeout 4500 s projects 7.88 CU from the observed night-1 burn rate; internal 3600 s budget leaves 900 s for final artifact transfer. Host monitor stops at cumulative 24.5 CU.
Next: final night 3, 2026-11-23 00:30-06:30 CET, preferably at or after 02:00, same frozen plan. No further night-2 allocation.

## Final continuation attempt 1 (2026-11-22 CET): transport blocked
Scientist amendment 7076258204 permits any hour after #541/#524 and first available H100/A100/L4/T4. Driver `b34681c9acda08cf186f851873efd1e4b56ff85a` preserves source `d869c1a394e03219eca40256c9c78f1f552bdc96`, frozen cells and order, and raises the per-cell cap to 2700 s. Controller preflight and driver compilation PASS.
H100 and A100 ALLOCATION_FAILED; NVIDIA L4 allocated (23034 MiB, driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0). Kernel/work exec returned success, then `colab download -s <session> /content/g1-crossover.json <output>/g1-crossover.json` failed (exit 1, DOWNLOAD_FAILED). No scientific artifact survived; remote output was discarded by the pinned controller. Cell completion is unknown. New local objective rescoring, CPU/CUDA comparison and #510 confirmation NOT_RUN; historical results remain unchanged. T4 NOT_RUN because L4 was the first allocated GPU.
Cleanup PASS on all three attempts; final fresh usage 0 assignments, 133.84 CU. Displayed new spend 0.00 CU; cumulative 15.35/25 CU; 9.65 CU remain. Work timeout 4500 s / internal budget 3600 s retains 900 s transfer margin, projected work spend 7.88 CU from night 1, host monitor stops at cumulative 24.5 CU.
What this tells us / next change to try: fallback allocation works; results transport failed. Architect recovery ruling is needed before retrying cells whose completion is unknown. Preserve a sanitized remote failure/traceback or persistent cell output in the next authorized attempt; no scientific or speed claim from this run.

## Final continuation attempt 2 (2026-11-22 CET): STARTED only
Recovery ruling 7078405964; driver `3a502232edb10ffe2e3ab4e9f77b98c3bb4ea6ea`; frozen library `d869c1a394e03219eca40256c9c78f1f552bdc96`, frozen cell order and 2700 s cap unchanged. H100, A100 and L4 allocation failed. Tesla T4 allocated (15360 MiB; driver 580.82.07; torch 2.14.1+cu130; CUDA 13.0).
Work exec returned 0; artifact download succeeded, containing only `{"status":"STARTED"}` (20 bytes). No completed cell; all three new scientific checks NOT_RUN. Sanitized log-tail exec returned 0 but output was a newline only. This readback cannot establish that no exception occurred: fd redirection may not capture notebook Python streams. Directory listing was conditional on download failure and was not needed. No same-session retry. Historical records remain unchanged; ruling 7078405964 supersedes attempt 1 completion uncertainty: none completed.
All four cleanup readbacks PASS; final 0 assignments, 133.84 CU, displayed spend 0.00 CU; cumulative 15.35/25 CU, 9.65 remain. Internal 3600 s budget / work timeout 4500 s / host 24.5 CU stop preserved.
What this tells us / next change to try: fallback T4 allocation and initial artifact transport work, but driver startup still fails before a completed cell. Use an explicit foreground Python subprocess wrapper that redirects stdout/stderr to the log and records its actual exit code, subject to Architect recovery ruling; no numerical or timing claim from attempt 2.


## Final continuation attempt 3 (2026-11-22): real subprocess wrapper
Ruling 7079058649; committed driver unchanged at e067247; frozen library d869c1a394e03219eca40256c9c78f1f552bdc96, cells/order/2700 s cap unchanged. Host kernel-globals preflight PASS: no NameError; real driver exit captured after a stubbed first network step.
Allocation/cleanup: H100: ALLOCATION_FAILED, A100: ALLOCATION_FAILED, L4: allocated.
Observed device: {"nvidia_smi": [{"name": "NVIDIA L4", "memory_total_mib": 23034, "driver_version": "580.82.07"}], "torch": {"status": "AVAILABLE", "version": "2.14.1+cu130", "cuda": "13.0", "name": "NVIDIA L4", "capability": [8, 9]}}.
Driver subprocess exit: 0; controller: None.
| k | m | method | seconds/status | logdet | returned floor |
|---|---|---|---|---|---|
| 3 | 1000 | fedorov | 8.79464928500002 | 19.99210978218451 |  |
| 3 | 1000 | modified_fedorov | 4.324637834000015 | 19.917102261222833 |  |
| 3 | 1000 | detmax | 7.198036080999998 | 19.99210978218451 |  |
| 5 | 1000 | fedorov | 7.572735434000009 | 49.62078438346606 |  |
| 5 | 1000 | modified_fedorov | 7.465130748000007 | 49.62078438346606 |  |
| 5 | 1000 | detmax | 7.724672249999998 | 49.62078438346606 |  |
| 7 | 1000 | fedorov | 19.37627909699998 | 95.77972507385135 |  |
| 7 | 1000 | modified_fedorov | 19.745858391000013 | 95.77972507385135 |  |
| 7 | 1000 | detmax | 19.663633465999965 | 95.77972507385135 |  |
| 3 | 10000 | fedorov | 180.43315084200003 | 21.27450044494405 |  |
| 3 | 10000 | modified_fedorov | 28.586297849999994 | 21.181697749824256 |  |
| 3 | 10000 | detmax | 138.136914331 | 21.274500444944053 |  |
| 5 | 10000 | fedorov | 1261.470988025 | 56.7516740899648 |  |
| 5 | 10000 | modified_fedorov | 171.18784787699997 | 56.48425485671348 |  |
| 5 | 10000 | detmax | 358.8465012060001 | 56.77632526255357 |  |
| 7 | 10000 | fedorov | 199.93528479700035 | 103.215613119547 |  |
| 7 | 10000 | modified_fedorov | 196.03564263999988 | 103.215613119547 |  |
| 7 | 10000 | detmax | 197.08180929599985 | 103.215613119547 |  |
| 5 | 100000 | cpu | TIMEOUT |  |  |
| 5 | 100000 | cuda | NOT_RUN |  |  |
| 7 | 100000 | cpu | NOT_RUN |  |  |
| 7 | 100000 | cuda | NOT_RUN |  |  |
| 3 | 1000000 | cuda | NOT_RUN |  |  |
| 3 | 1000000 | cpu | NOT_RUN |  |  |
Largest m reached, cpu: None.
Largest m reached, cuda: None.
Largest m reached, fedorov: 10000.
Largest m reached, modified_fedorov: 10000.
Largest m reached, detmax: 10000.
Local saved objective rescoring: 18 PASS, 0 FAIL at 1e-9 relative. Same-host CPU/CUDA agreement: "NOT_RUN".
C3 CUDA GLM (warmup excluded): [{"power": [0.9929, 0.8842000000000001, 0.8781], "nonconverged": 0, "separated": 71, "seconds": 0.4147639530000049, "threads": 12, "peak_gpu_bytes": 133902336, "status": "PASS", "k": "glm", "m": 10000, "method": "cuda", "criterion": "binomial", "warmup": false}]. Historical CPU statistical comparison: [{"reference": "Historical accepted A100-host CPU nsim=10000, seed 0; not a same-host timing comparison", "CPU": [0.9928, 0.8816, 0.8747], "CUDA": [0.9929, 0.8842000000000001, 0.8781], "MATCH": [true, true, true]}]. No cross-host timing ratio.
GPU wins only in measured same-host pairs: []. One GPU per timing table; no A100/L4/T4 timing conflation.
All 3 cleanup readbacks PASS; final 0 assignments, 131.95 CU; cumulative 17.24/25 CU, remaining 7.76. No same-session retry.
What this tells us / next change to try: the real subprocess wrapper reaches measured cells and confirms the prior kernel __file__ launch diagnosis. Missing/timed-out/error cells remain partial evidence. If the long reference cells consume the remaining budget before CPU/CUDA pairs, the next proposed change is to prioritize a paired TorchOED cell before long PyDOE calls, subject to a new Architect ruling. No order change or retry was made in this attempt.

## Attempt 4/6 (2026-11-26): prioritize TorchOED paired cells
Rulings 7080475080 / 7197505476 / 7203940085: any time and available GPU; frozen library d869c1a, driver ec7e0fc, six CUDA/CPU cells in the prescribed order. Prior 18 PyDOE reference cells and C3 GLM are cited from attempt 3 above, not rerun.
Allocation: H100: ALLOCATION_FAILED, A100: ALLOCATION_FAILED, L4: allocated. Observed device and versions: {"nvidia_smi": [{"name": "NVIDIA L4", "memory_total_mib": 23034, "driver_version": "580.82.07"}], "torch": {"status": "AVAILABLE", "version": "2.14.1+cu130", "cuda": "13.0", "name": "NVIDIA L4", "capability": [8, 9]}}.
| k | m | method | seconds / status | logdet | returned floor | peak GPU bytes |
|---|---|---|---|---|---|---|
| 5 | 100000 | cuda | 102.882662932 | 59.2955345215783 | 0.9763343515837629 | 592449536 |
| 5 | 100000 | cpu | 754.9892664230001 | 59.295534521578304 | 0.9763343515837629 | 0 |
| 7 | 100000 | cuda | 93.71315486100002 | 116.80849172968863 | 0.9557194734951894 | 213503488 |
| 7 | 100000 | cpu | 66.00600667999993 | 116.80849172968864 | 0.9557194734951894 | 0 |
| 3 | 1000000 | cuda | TIMEOUT |  |  |  |
| 3 | 1000000 | cpu | NOT_RUN |  |  |  |
Local saved-ID objective rescoring: 4 PASS, 0 FAIL at 1e-9 relative. Same-host CPU/CUDA agreement and speedup: [{"k": 5, "m": 100000, "CPU_status": "PASS", "CUDA_status": "PASS", "agreement": "MATCH", "speedup": 7.338352691376273, "CPU": 59.295534521578304, "CUDA": 59.2955345215783}, {"k": 7, "m": 100000, "CPU_status": "PASS", "CUDA_status": "PASS", "agreement": "MATCH", "speedup": 0.7043408876576964, "CPU": 116.80849172968864, "CUDA": 116.80849172968863}, {"k": 3, "m": 1000000, "CPU_status": "NOT_RUN", "CUDA_status": "TIMEOUT", "agreement": "NOT_RUN", "speedup": "NOT_RUN"}].
Largest m reached this attempt: cpu 100000, cuda 100000.
GPU wins only on completed measured pairs: [{"k": 5, "m": 100000, "CPU_status": "PASS", "CUDA_status": "PASS", "agreement": "MATCH", "speedup": 7.338352691376273, "CPU": 59.295534521578304, "CUDA": 59.2955345215783}]. No speedup inferred from TIMEOUT or cross-host data.
Cleanup: 3 readbacks PASS; final 0 assignments; 329.75 CU. This attempt 2.20 CU, cumulative 19.44/25, remaining 40.56 under latest 60 CU task cap; November known spend since Nov19 19.60 CU (full month NOT_VERIFIED: pre-Nov19 usage not reconciled). Frozen attempt stayed within its original cap. Balance top-up of 200 CU does not reset task spend. No same-session retry.
Next change to try: resume any unfinished cells in a later authorized attempt; preserve completed measurements and caps. No library or tuning change.

## G1-M: million-candidate continuation (#595) — BLOCKED
Library frozen at 89bab8d2c0d1393c6b391760a372bf19dee160b1; driver 655ac6fb832e7e031c8f17b7b7e3001e0ec1f9ea. Frozen eight-cell order, 7200 s per cell, 28800 s internal budget; seed 0, float64, one restart. No completed cell recovered.
Original host: T4 requested; kernel identity, driver, CUDA, torch and threads NOT_VERIFIED (no recovered science artifact). H100/A100/L4 allocation failed with cleanup PASS; T4 session history records creation at 00:14:27 UTC and termination at 00:51:01 UTC. The local controller no longer existed when this run resumed; only a STARTED checkpoint survived. Cleanup readback PASS: no active sessions and zero assignments, 329.25 CU.
Resume host: provider status reported A100; kernel identity, driver, CUDA, torch and threads NOT_RUN. H100 allocation failed; A100 kernel probe exec TIMEOUT after 90 s (KERNEL_PROBE_FAILED), before science. Both controller cleanup readbacks PASS; zero assignments, 329.08 CU. No further allocation this run.

### Original T4 (identity NOT_VERIFIED)
| Cell | k | m | method | status |
|---|---|---|---|---|
| 1 | 3 | 1000000 | cuda | NOT_RUN |
| 2 | 3 | 1000000 | cpu | NOT_RUN |
| 3 | 5 | 1000000 | cuda | NOT_RUN |
| 4 | 5 | 1000000 | cpu | NOT_RUN |
| 5 | 5 | 100000 | cuda | NOT_RUN |
| 6 | 5 | 100000 | cpu | NOT_RUN |
| 7 | 5 | 100000 | cuda | NOT_RUN |
| 8 | 5 | 100000 | cpu | NOT_RUN |

### Resume A100 (provider hardware; kernel NOT_VERIFIED)
| Cell | k | m | method | status |
|---|---|---|---|---|
| 1 | 3 | 1000000 | cuda | NOT_RUN |
| 2 | 3 | 1000000 | cpu | NOT_RUN |
| 3 | 5 | 1000000 | cuda | NOT_RUN |
| 4 | 5 | 1000000 | cpu | NOT_RUN |
| 5 | 5 | 100000 | cuda | NOT_RUN |
| 6 | 5 | 100000 | cpu | NOT_RUN |
| 7 | 5 | 100000 | cuda | NOT_RUN |
| 8 | 5 | 100000 | cpu | NOT_RUN |

No saved IDs or objective exist: dense rescoring 0 PASS, 0 FAIL, 8 NOT_RUN. CPU/CUDA agreement and speedup NOT_RUN. Largest m reached in this task: CPU NOT_RUN, CUDA NOT_RUN; historical completed same-host scale remains 100000.
Repeated k=5,m=100000 timing spread: CPU NOT_RUN, CUDA NOT_RUN (zero completed repeats; no min/max).
Cleanup: five controller readbacks PASS plus original T4 recovery readback PASS; final zero assignments. Task spend 0.67/60 CU, remaining 59.33 CU. November known since Nov19 20.27 CU; full calendar month NOT_VERIFIED (pre-Nov19 unreconciled). No top-up treated as a reset.
Next change to try: Architect review of the 90 s A100 kernel-start timeout, then resume the frozen cells from the first missing result on a later authorized run; preserve completed cells and separate hosts. No speedup claim from NOT_RUN.


## G1-M detached retry recovery (2026-11-27)

Frozen library `89bab8d2c0d1393c6b391760a372bf19dee160b1`, driver `655ac6fb832e7e031c8f17b7b7e3001e0ec1f9ea`; kernel timeout 300 s. Existing detached wrapper exited with `CalledProcessError` from `colab usage`; controller/exec processes were absent at recovery and WSL init had restarted. The causal link between those observations is NOT_VERIFIED. No new controller code or allocation during recovery. Colab session remained active; recovered its checkpoint before releasing it. The checkpoint's top-level PASS is transport/driver status, **not** a completed scientific measurement.

### Detached Tesla T4 host (sae-g1-595-resume3-t4)

Observed Tesla T4 15360 MiB, NVIDIA driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0, capability 7.5; scipy 1.18.1 and pydoe 1.6.0. Threads NOT_VERIFIED (checkpoint does not record them). No per-cell timings, logdet, floor, peak bytes or IDs were saved for the timed-out cells; these quantities are NOT_RUN, not inferred from the 7200 s cap.

| Cell | k | m | method | status |
|---|---|---|---|---|
| 1 | 3 | 1000000 | cuda | TIMEOUT |
| 2 | 3 | 1000000 | cpu | TIMEOUT |
| 3 | 5 | 1000000 | cuda | TIMEOUT |
| 4 | 5 | 1000000 | cpu | NOT_RUN |
| 5 | 5 | 100000 | cuda | NOT_RUN |
| 6 | 5 | 100000 | cpu | NOT_RUN |
| 7 | 5 | 100000 | cuda | NOT_RUN |
| 8 | 5 | 100000 | cpu | NOT_RUN |

Zero completed cells, objective rescore 0 PASS / 0 FAIL / 8 NOT_RUN; CPU/CUDA agreement and speedup NOT_RUN. Largest completed m on this host: CPU NOT_RUN, CUDA NOT_RUN; historical 100000 remains unchanged. Repeated 100000 timing spread: zero completed repeats, min/max NOT_RUN.

Recovery cleanup PASS: `colab stop -s sae-g1-595-resume3-t4` terminated session; `colab sessions` reported no active sessions; `colab usage` reported zero assignments and 0.00 CU/hr, balance 321.34 CU. Detached attempt 7.74 CU; task total 8.41/60 CU (remaining 51.59); November known since Nov19 28.01 CU, full calendar month NOT_VERIFIED. No top-up reset.

Next change to try: Architect ruling on detached-controller survival across WSL/network failure before another authorized frozen-cell retry. BLOCKED; no speed or agreement claim.


## G1-M detached retry 4 (2026-11-27)

Per Architect ruling 7213416955, the three Tesla T4 7200 s TIMEOUT cells above are recorded results and were not rerun. Resume targeted (5, 1000000, cpu), then the four 100000 spread cells, at frozen library 89bab8d and driver 655ac6f, kernel timeout 300 s. Existing controller launched detached; no mid-run usage polling. H100, A100, L4 and T4 each returned ALLOCATION_FAILED before creating a session. These five cells remain NOT_RUN with reason: all four authorized allocation paths exhausted before science. No new device identity or measurement inferred.

Cleanup PASS on all four paths: no created session, zero assignments, unchanged balance 321.34 CU. Additional spend 0.00 CU; task 8.41/60 CU; November known since Nov19 28.01 CU, full month NOT_VERIFIED. Objective rescore 0 PASS / 0 FAIL / 8 NOT_RUN; CPU/CUDA agreement and speedup NOT_RUN. Largest completed m remains 100000 for both methods on CPU and CUDA in historical evidence; million-candidate cells on T4 TIMEOUT at 2 h. The requested 100000 repeat spread remains NOT_RUN (no repeats measured).

Next change to try: Architect review of allocation availability before a later retry of only the five unfinished cells; no algorithm or speed claim from these allocation outcomes.


## G4-GLM attempt_glm1e7 — #612, 2026-11-27

Library frozen at 94361f75319744ccaf2ebc716d08feeb2e53b9b7; driver f0980d3c22b7d6f763876fe81bce128363c8d143. Warmup N=10000 seed0 CUDA; A N=100000 seeds0–4, B N=1000000 seeds0–9, each CUDA then CPU, float64, alpha=.2, max_elements=N*(90+9), frozen 90x3 input. Resume skips recorded cells, per-cell cap7200s, internal cap8h.

H100/A100/L4/T4 each ALLOCATION_FAILED before a session was created. All 30 measured cells plus excluded warmup NOT_RUN, no device/driver/CUDA/torch/thread identity observed. Per-host min/median/max seconds for either N/method: NOT_RUN. Pooled power ± SE, CPU/CUDA agreement per coefficient and speedups: NOT_RUN; zero measured seeds. No scientific call ran locally or remotely.

Required pooled-agreement and PASS-cell range/mc_se checks NOT_RUN (no measurements). Driver compile PASS. Four allocation/cleanup records and three history-preservation checks PASS. Initial local preflight missing temp directory fixed by mkdir; preflight2 PASS before allocation. Controller uses the unchanged pinned transport from #595, no usage polling during work.

Cleanup PASS on all four attempts; fresh sessions readback no active sessions; usage zero assignments, 0.00 CU/hr, 321.34 CU. Task0/60CU (expected25); November known since Nov19 ≥28.01CU; full calendar month NOT_VERIFIED (no inferred full-month total). No December use. Historical evidence preserved.

Next change to try: retry unchanged G4 protocol on the next Engineer run when a GPU allocates; no tuning or library change. No timing or agreement claim.


### G4-GLM retry 2 — 2026-11-27 (#612, Architect ruling 7216931317)

Frozen library 94361f75319744ccaf2ebc716d08feeb2e53b9b7; driver f0980d3c22b7d6f763876fe81bce128363c8d143. H100/A100/L4 ALLOCATION_FAILED with cleanup PASS; T4 allocated. Observed Tesla T4 (15360 MiB), driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0, Python 3.13.16. CPU and CUDA on the same host, float64; PASS cells report two CPU threads (failed-cell threads NOT_VERIFIED). One excluded CUDA warmup; five seeds at 100000 then ten at 1000000, CUDA then CPU. Time includes tensor creation and CUDA synchronization; no compilation. Settings unchanged.

| N | method | seeds PASS | seconds min / median / max | pooled N | power +/- MC SE (3 coefficients) |
|---|---|---|---|---|---|
| 100000 | cuda | 5/5 | 2.252436 / 2.316147 / 2.328300 | 500000 | 0.992864000 +/- 0.000119038; 0.883558000 +/- 0.000453615; 0.878656000 +/- 0.000461778 |
| 100000 | cpu | 5/5 | 12.955198 / 13.119114 / 13.930725 | 500000 | 0.992772000 +/- 0.000119798; 0.884568000 +/- 0.000451901; 0.877622000 +/- 0.000463469 |

N=100000: median CPU/CUDA speedup 5.664198x; pooled agreement MATCH, MATCH, MATCH. Absolute differences [9.199999999998099e-05, 0.0010100000000000664, 0.0010339999999999794]; 4-SE bands [0.00067553436081372, 0.0025611916852090553, 0.002616998334153081].

| N | method | seeds PASS | seconds min / median / max | pooled N | power +/- MC SE (3 coefficients) |
|---|---|---|---|---|---|
| 1000000 | cuda | 10/10 | 19.296174 / 19.471909 / 19.505934 | 10000000 | 0.993016700 +/- 0.000026334; 0.884667800 +/- 0.000101010; 0.878068000 +/- 0.000103472 |
| 1000000 | cpu | 0/10 | NOT_RUN | NOT_RUN | NOT_RUN |

N=1000000 CPU/CUDA pooled agreement and median speedup: NOT_RUN (0/10 CPU cells PASS). CPU ERROR cells returned nonzero with empty stderr; the frozen driver does not retain the subprocess return code, so cause (including OOM) is NOT_VERIFIED. Failed-cell seconds and threads are NOT_VERIFIED. No failed cells rerun. All PASS-cell power ranges and recomputed MC SE checked locally at 1e-12. Pooled independent seed counts use rounded rejection totals; comparison rule |p_cpu-p_cuda| <= 4 sqrt(SE_cpu^2+SE_cuda^2). Results as-is: {'PASS': 21, 'TIMEOUT': 0, 'ERROR': 10, 'NOT_RUN': 0} (includes excluded warmup). Peak GPU bytes 12546044416. Nonconverged and separated counts retained per cell in results.json.

Cleanup 4/4 PASS; fresh sessions none, zero assignments, 0.00 CU/hr. Balance 321.17 CU; retry/task 0.17/60 CU; November >= 28.18 known since Nov19, full month NOT_VERIFIED. Prior history unchanged. No usage polling during cells.

Next change to try: in a separate scoped task, retain failed subprocess return codes to diagnose the million-simulation CPU failure before considering chunking. Retain CPU default outside measured same-host cases.


### G4-GLM high-RAM host — 2026-11-28 (#620)

Library c72948fc815c5eac53a903ec1b8de4b7ab78ee78; driver e42f855aa211556a568e40d4ea3d41778d6c124e. A100 ALLOCATION_FAILED; L4 allocated. Observed NVIDIA L4 (23034 MiB), driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0, Python 3.13.16. Host RAM 56863301632 bytes. CPU/CUDA float64 on this same host; excluded CUDA N=10000 warmup then N=1000000 seeds0–9 CUDA then CPU. One timed call per cell, transfer-inclusive with CUDA synchronization, no compilation. Internal wall cap8h, cell cap7200s; no retries/tuning.

| method | PASS seeds | seconds min / median / max | pooled N | power +/- MC SE (3 coefficients) | peak RSS bytes | threads |
|---|---|---|---|---|---|---|
| cuda | 10/10 | 5.004875 / 5.014523 / 5.040341 | 10000000 | 0.993016700 +/- 0.000026334; 0.884667800 +/- 0.000101010; 0.878068000 +/- 0.000103472 | 1070608384 | [12] |
| cpu | 10/10 | 33.141258 / 33.627583 / 33.914699 | 10000000 | 0.992942100 +/- 0.000026473; 0.884600800 +/- 0.000101036; 0.877904100 +/- 0.000103532 | 13169909760 | [12] |

Median same-host CPU/CUDA speedup 6.706039x. Pooled coefficient agreement: {'delta': [7.459999999992473e-05, 6.700000000003925e-05, 0.0001638999999999946], 'four_se_band': [0.0001493592692467393, 0.0005714723556323893, 0.0005854954532075413], 'verdict': ['MATCH', 'MATCH', 'MATCH']}. Every PASS cell: power in [0,1] and MC SE independently recomputed locally at1e-12; 21 PASS0FAIL including warmup. Statuses: {'PASS': 21, 'ERROR': 0, 'TIMEOUT': 0, 'NOT_RUN': 0}.

Compared with #614 Tesla T4 CUDA: quality only, different host; no cross-host speedup. {'prior_power': [0.9930167, 0.8846678, 0.878068], 'prior_mc_se': [2.6333502465699517e-05, 0.00010101023890832057, 0.00010347201910468358], 'delta': [0.0, 0.0, 0.0], 'four_se_band': [0.00014896478532711038, 0.0005714001992107738, 0.000585326130975886], 'verdict': ['MATCH', 'MATCH', 'MATCH']}. Prior CPU OOM hypothesis remains NOT_VERIFIED: no current cell failed; no SIGKILL reproduced. CPU peak RSS now measured above13GB on a56.9GB host. GPU peak bytes retained per cell.

Cleanup2/2PASS; final sessions none, zero assignments, rate0.00CU/hr. Task 0.18/60CU; November known since Nov19 >= 28.36CU, full month NOT_VERIFIED. No usage polling during cells. All history retained. Initial local preflight failed (missing temp directory); created directory and used fresh output path before allocation.

Next change to try: measure W19 bootstrap CPU/CUDA under a new Architect START; keep library CPU default outside measured workloads. No source/library, matrix, held-out, R or search changes.


### G1-M resumable D retry — 2026-11-28 (#637), BLOCKED

Library b9d4e50d56eeed862bfd431ce06aeef8f737631a; driver 58cb48436965d74d2f1d807953405dc1ded61762. H100 and A100 allocation failed. L4 allocated: NVIDIA L4, 23034 MiB, driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0; kernel probe PASS. Controller work exec remained active but no g1-driver.log or g1-crossover.json existed; stopped by Engineer after 423.7 s session. No cell is claimed executed. Remote Python, CPU threads and host RAM NOT_VERIFIED; no timing or objective evidence. The CLI default is OAuth2; explicit OAuth2 diagnostics had the same failure. Cause NOT_VERIFIED.

| host | cells | seconds | logdet | returned floor | peak GPU bytes |
|---|---|---|---|---|---|
| NVIDIA L4 | all 8 NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED |

Largest completed m this attempt: none for CPU or CUDA (historical D maximum remains 100000). CPU/CUDA agreement, speedup and three-repeat timing spread NOT_RUN. Matrix unchanged. Cleanup 3/3 PASS; fresh zero sessions/assignments and rate 0. Task 0.11/60 CU; known November since Nov19 >=28.53 CU, full month NOT_VERIFIED. T4 not attempted after controller launch failure. Local first clone failed because WSL cannot resolve the Windows worktree pointer; used a Git bundle before allocation.

Next change to try: diagnose/retry the unchanged controller launch on the next Engineer run, with no completed cells to rerun. No scientific tuning.


### G1-M unchanged retry — 2026-11-28 (#637), Tesla T4

Architect-authorized retry: L4 allocation failed (cleanup PASS); T4 launch succeeded with unchanged driver 58cb48436965d74d2f1d807953405dc1ded61762 and library b9d4e50d56eeed862bfd431ce06aeef8f737631a. Frozen cells, 7200 s per-cell cap and 8 h internal wall unchanged. No completed cell rerun.

Tesla T4, driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0, Python 3.13.16; CPU 1 thread; host RAM 13605818368 bytes. All reported numbers float64, one restart, seed 0; transfer-inclusive synchronized CUDA timer.

| k | m | method | repeat | status | seconds | logdet | returned floor | peak RSS bytes | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 100000 | cuda | 0 | PASS | 54.48100996000005 | 21.74694934757779 | 0.9733020143258417 | 1203433472 | 566679552 |
| 3 | 100000 | cpu | 0 | PASS | 652.019211022 | 21.74694934757779 | 0.9733020143258417 | 1232072704 | 0 |
| 3 | 1000000 | cuda | 0 | TIMEOUT | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED | NOT_VERIFIED |
| 3 | 1000000 | cpu | 0 | TIMEOUT | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED | NOT_VERIFIED |
| 5 | 1000000 | cuda | 0 | TIMEOUT | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED | NOT_VERIFIED |
| 5 | 1000000 | cpu | 0 | TIMEOUT | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED | NOT_VERIFIED |
| 3 | 1000000 | cuda | 1 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED | NOT_VERIFIED |
| 3 | 1000000 | cuda | 2 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN | NOT_VERIFIED | NOT_VERIFIED |

Same-host pairs (CPU/CUDA; ratio >1 means CUDA faster): [{"k": 3, "m": 100000, "relative_difference": 0.0, "match": true, "cpu_over_cuda": 11.967825330343773, "ids_equal": true}].
Largest completed m: cpu 100000, cuda 100000.
Three-repeat million-candidate CUDA timing spread: NOT_RUN (0/3 complete).

Every PASS objective independently rescored locally from saved ids with dense float64 slogdet at 1e-9 relative. Four million-candidate cells TIMEOUT; the final CPU cell used the remaining internal 8 h budget, so its cap was shorter than 7200 s. Both remaining CUDA timing repeats NOT_RUN after wall-budget exhaustion. No million pair, speedup or timing spread is claimed; matrix unchanged. Error/timeout rows are recorded as-is; their unobserved per-cell threads/peaks are NOT_VERIFIED. No scientific tuning.

Cleanup 5/5 PASS including prior attempts; fresh zero sessions/assignments, rate0. Task 10.03/60 CU (including 0.10 CU settled after controller cleanup); known November since Nov19 >= 38.45 CU, full month NOT_VERIFIED. No usage polling during cells.

Next change to try: Architect review of these unchanged-protocol measurements; no further tuning within #637.

### D scaling and k=2 scans - 2026-11-29 (#648), IN PROGRESS

Frozen library `d66fa7567b0070093160c45f06031dc52aaf10eb`, unchanged driver `f23c238bf0518d1e82eee5e33d61fbfce663edb2`. Architect ruling 7253031304: in-run mode; download completed checkpoints; predict CUDA time by the squared size ratio and CPU 200000 at 2600s, reserve 600s setup. Per-cell cap remains 7200s. No completed cell rerun.

Tesla T4; driver580.82.07, torch2.14.1+cu130, CUDA13.0, Python3.13.16, CPU1 thread, host RAM13605818368 bytes. Float64, seed0, one restart, synchronized transfer-inclusive CUDA timing. Original and resumed hosts remain separate.

Host `d648-t4`:

| m | method | repeat | status | seconds | logdet | returned floor | k2 passes | stop reason | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| 100000 | cuda | 0 | PASS | 52.74736482200001 | 21.74694934757779 | 0.9733020143258417 | 1.0 | LOCAL_2_NUMERICAL | 566679552 |

Host `d648-resume-t4`:

| m | method | repeat | status | seconds | logdet | returned floor | k2 passes | stop reason | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| - | - | - | INTERRUPTED, no new cell recovered | - | - | - | - | - | - |

Host `d648-inrun1-t4`:

| m | method | repeat | status | seconds | logdet | returned floor | k2 passes | stop reason | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| 200000 | cuda | 0 | PASS | 174.684854361 | 21.885186242957136 | 0.9772416155575121 | 1.0 | LOCAL_2_NUMERICAL | 603686912 |
| 200000 | cuda | 1 | PASS | 173.667073072 | 21.885186242957136 | 0.9772416155575121 | 1.0 | LOCAL_2_NUMERICAL | 603686912 |
| 200000 | cuda | 2 | PASS | 173.88706973 | 21.885186242957136 | 0.9772416155575121 | 1.0 | LOCAL_2_NUMERICAL | 603686912 |

d648-t4 m=100000 repeat=0: seconds per 10^12 scanned k2 pairs = 55.5463135735.
d648-inrun1-t4 m=200000 repeat=0: seconds per 10^12 scanned k2 pairs = 45.9791237536.
d648-inrun1-t4 m=200000 repeat=1: seconds per 10^12 scanned k2 pairs = 45.7112316573.
d648-inrun1-t4 m=200000 repeat=2: seconds per 10^12 scanned k2 pairs = 45.7691373847.

Local dense slogdet rescoring at frozen source: 4 PASS / 0 FAIL at 1e-9 relative. b per session and cross-session same GPU model = NOT_RUN (only two repeat-0 sizes); predicted million time NOT_RUN. CPU/CUDA 200000 pair and full five-repeat spread NOT_RUN. Remaining cells retain NOT_RUN reason: predicted cell time plus 600s setup exceeds in-run remaining budget. No TIMEOUT claimed.

Prior sessions lost with 0.48 and 0.41 CU used; exact termination cause NOT_VERIFIED (logs lack termination timestamps). In-run session downloaded all new completed cells and cleaned up before run end. Cleanup all sessions PASS; fresh assignments0/rate0. Task 1.07/60 CU; November loop ledger >= 39.52 CU, balance floor250.90 intact. Matrix unchanged.

Next change to try: continue first missing cells in a longer bounded in-run session; reserve one remaining CUDA 200000 repeat for the same-host CPU pair. Preserve all completed cells and host provenance; no tuning.

### D scaling controller failure - 2026-11-29 (#648), BLOCKED

T4/H100/A100 allocation failed; cleanup3/3 PASS, zero CU. L4 allocated: NVIDIA L4 23034MiB, driver580.82.07, torch2.14.1+cu130, CUDA13.0. Controller d648-inrun2-l4 ended WORK_EXEC_FAILED after902.366s; exec marked TIMEOUT, driver-exit download timed out, final artifact contains only the unchanged four prior PASS cells. No new result, no per-cell TIMEOUT claim, no result assigned to the L4 host. The existing five NOT_RUN cells and all separate host tables remain as-is.

Controller WORK_EXEC_FAILED: exec marked TIMEOUT before 7800s cap; a 25s checkpoint-download TimeoutExpired can escape monitored() into cli(), causing exec TIMEOUT classification and cleanup. Remote termination cause NOT_VERIFIED; no new completed cell recovered. Not a per-cell TIMEOUT.

A controller checkpoint-download timeout now continues the active cell in task-local inrun3.py; deterministic fake-process self-check1 PASS0 FAIL, no CLI calls or allocation. Live validation remains pending. Earlier four dense rescoring PASS checks reused (source/results unchanged); historical JSON outside attempt_d_scaling_w19 preserved3 PASS0 FAIL.

L4 cleanup PASS, fresh sessions0/assignments0/rate0; balance309.40. This session0.43CU; task1.50/60CU; November loop ledger>=39.95CU, floor250.90 intact. One session with no new completed cell since the last successful in-run session; Architect stop rule is two.

Next change to try: resume the corrected controller in a dedicated in-run cycle from inrun1-T4/g1-crossover.json (four PASS), skipping every completed key. Reserve CUDA200000 repeat4 for the same-session CPU pair. No science rerun, source or matrix change.

### D scaling continuation — 2026-11-29 (#648), IN PROGRESS

In-run fallback; resume from the four completed cells in inrun1-T4/g1-crossover.json; no completed key rerun. T4, H100 and A100 allocation failed; L4 allocated. Corrected checkpoint-timeout handling recovered four download timeouts and stayed active until cell completion; counter of consecutive sessions with no progress resets to zero. Final artifact DOWNLOAD_FAILED after driver exit0; only the saved five-PASS checkpoint is recovered. CUDA200000 repeat3 result is NOT_VERIFIED and must not be rerun; repeat4 remains reserved. No per-cell error or timeout is claimed. Every allocation attempt cleanup confirmed. 1500s scheduling budget: CUDA prediction from the preceding CUDA time and squared size ratio, CPU prediction2600s, reserve600s setup. Per-cell7200s cap unchanged. Repeat4 reserved for the future same-session CPU pair.

Host `d648-inrun4-l4`: {"device": {"nvidia_smi": [{"name": "NVIDIA L4", "memory_total_mib": 23034, "driver_version": "580.82.07"}], "torch": {"status": "AVAILABLE", "version": "2.14.1+cu130", "cuda": "13.0", "name": "NVIDIA L4", "capability": [8, 9]}}, "environment": {"torch": "2.14.1+cu130", "cuda": "13.0", "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]"}, "host_ram_bytes": 56863301632}

| m | method | repeat | status | seconds | logdet | returned floor | k2 passes | stop reason | peak GPU bytes |
|---|---|---|---|---|---|---|---|---|---|
| 400000 | cuda | 0 | PASS | 679.396176167 | 21.979904957608536 | 0.9764050759253889 | 1.0 | LOCAL_2_NUMERICAL | 618782720 |
Seconds per 10^12 scanned k2 pairs: 44.7016986599 (m=400000, repeat=0).

Dense local rescore 5 PASS / 0 FAIL, 1e-9 relative. Host tables remain separate. Per-session b and cross-session same-model b remain NOT_RUN: no model has three repeat-0 sizes. Predicted million time, CPU/CUDA200000 pair and complete five-repeat spread NOT_RUN. Remaining 4 cells retain explicit NOT_RUN reasons, not TIMEOUT.

Cleanup4/4 PASS; final fresh sessions0/assignments0/rate0, balance308.97. Task 1.93/60 CU; November loop ledger >= 40.38 CU; floor250.90 intact. Matrix unchanged.

Next change to try: continue first missing cells in a longer bounded in-run session, with CPU200000 and reserved CUDA repeat4 together (same session). Resume from inrun4-recovered.json and explicitly SKIP repeat3 because its completion is NOT_VERIFIED after the final artifact was lost. Preserve the L4 and T4 tables separately; never pool models. No tuning or completed-cell reruns.

### D scaling final disposition — 2026-11-29 (#648), CLOSED TO SAMPLING

Architect ruling [7257233251](https://github.com/JohnnyZPiggy/TorchOED/issues/648#issuecomment-7257233251) closes this task for the week-21 GPU goal. No further session or rerun. Five PASS cells stand; CUDA200000 repeat3 remains NOT_VERIFIED. CUDA800000, CPU200000, CUDA200000 repeat4, the same-host pair (required check 2), and complete five-repeat spread are NOT_RUN: closed by Architect ruling for the week-21 GPU goal. Earlier continuation instructions above are historical and superseded.

There are three CUDA repeat-0 PASS cells overall (100000 T4, 200000 T4, 400000 L4), but no session has three, and neither GPU model has three. Per-session and same-model cross-session exponent b and the million-candidate prediction therefore remain NOT_RUN; different GPU models are not pooled. Required check 1: frozen-source dense rescore 5 PASS / 0 FAIL at 1e-9 relative, as already recorded.

Next change to try for the next long GPU task: retain inrun3/4 checkpoint-download timeout recovery (four transient timeouts recovered), and extend it to retry final-artifact downloads after the observed final timeout. This is a controller suggestion only; tools/g1_driver.py stays unchanged in this revision.

Final fresh cleanup readback: no active server sessions, assignments0, rate0.00 CU/hr, balance308.97. Task1.93/60 CU; November loop ledger >=40.38 CU; balance floor250.90 intact. No new allocation or CU this closing run. Task-owned scratch remains under .sae-648-20261129/scratch and D:/sae-scratch/.sae-648-20261129 until merge.
