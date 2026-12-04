# FP32/TF32 repeat (#741 run3): NOT_RUN
One H100/A100/L4 pass, exit 1 each: H100 ALLOCATION_FAILED (provider detail not preserved); A100/L4 Service Unavailable. No T4.
The inherited H100 quota/entitlement label was hardcoded, so that cause is NOT_VERIFIED; no retry to recover error text.
GPU model and remote Python/torch/CUDA/driver: NOT_RUN (no runtime allocated); CLI 0.7.4.
Frozen adapter 399666419e1a1675c97a4a9cd20cfe536c891f6f; library 0047dd42f2568a080030b283b0567316c8201a0f.
Unchanged driver SHA256 e14c044a12998aa0558eb4326af5e66d2df709ebfa14021e13b6ad5cfb74f75f verified before allocation.
|criterion|path|n|search/warm s|bound/gap|total/fp64|
|---|---|---:|---|---|---|
|D|fp64|0|NOT_RUN|NOT_RUN|NOT_RUN|
|D|fp32|0|NOT_RUN|NOT_RUN|NOT_RUN|
|D|tf32|0|NOT_RUN|NOT_RUN|NOT_RUN|
|A|fp64|0|NOT_RUN|NOT_RUN|NOT_RUN|
|A|fp32|0|NOT_RUN|NOT_RUN|NOT_RUN|
|A|tf32|0|NOT_RUN|NOT_RUN|NOT_RUN|
No science, timing, certificate, TF32 flag or result artifact; no synthetic results.json.
Three prior DNS/auth checks passed; authenticated zero-runtime state refreshed immediately before allocation.
Verified D: Git executable and pre-stop hash/runtime custody hook; not invoked without an allocation.
Task CU 0.00; December 24.79 displayed / 26.56 conservative; budget 200, hard stop 185; balance 270.10 CU.
Colab runtime released: yes; explicit stop attempts and fresh authenticated 0 sessions / 0 assignments / 0.00 CU/hr.
Next change to try: later authorized unchanged TF32 run, preserving sanitized provider error detail in the local adapter.
