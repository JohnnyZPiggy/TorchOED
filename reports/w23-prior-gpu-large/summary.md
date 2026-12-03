# W23 large-prior GPU trial (#865)

NOT_RUN: no runtime was allocated; all20 frozen science calls NOT_RUN.
Exact provider error: [colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator on your account. Try a different one (e.g. --gpu T4) or omit --gpu/--tpu for a CPU runtime.
Accepted source fc545c87995495374ea394ee9f4dd1ee4edeee5d; frozen adapter3712666bde1711778fba466e483cd0a5a8c00cbb.
One H100 request, the strongest CLI-offered type; no allocation loop or scientific run.
GPU model/driver/Python/torch/CUDA: NOT_RUN because allocation failed. CLI0.7.4,authenticated OAuth2.
Frozen protocol remains N1024,m10000/100000,p2,batch256,50moves,seeds0–4,no timing repeats.
Deadline17:30UTC; limits3600s science/7200s allocation/10CU; no science time consumed.
Colab runtime released: yes; explicit stop and independent authenticated zero sessions/assignments,0.00CU/hr.
Task0CU; December conservative3.20CU (displayed2.92),hard185/budget200;balance291.97CU.
Initial detached local launch ended before clone/controller start; repaired by synchronous clone and hidden Windows WSL host before the single allocation. No source or experiment change.
Next change to try: request A100 next scheduled run,skipping the observed H100 entitlement rejection; no second request now.
