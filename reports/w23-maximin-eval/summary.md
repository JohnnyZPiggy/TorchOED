# W23 common-design maximin certificate evaluation

Source 2aa2a3086c3334bfea3e3a9df1ab7966c2d63539; Python 3.14.6, torch 2.15.0+cpu, CPU AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, one thread.
W22 frozen four scenarios/production weights reused; I moments fixed at uniform design. Local normalizer solves only, no common-design optimization/R/GPU.

D production: worst_efficiency_lower=0.99999999999999223, ratio_bound=0.99999999999999423; D check=PASS.
D uniform: worst_efficiency_lower=0.66666717706779333, ratio_bound=0.66460246640929366; D check=PASS.
A production: worst_efficiency_lower=0.30667625863674408, ratio_bound=0.080087481208299005; D check=not applicable.
A uniform: worst_efficiency_lower=0.34102313831281145, ratio_bound=0.30289503753153096; D check=not applicable.
I production: worst_efficiency_lower=0.99999116637894314, ratio_bound=0.99998078067168217; D check=not applicable.
I uniform: worst_efficiency_lower=0.66666717706795409, ratio_bound=0.66460311549212547; D check=not applicable.
Finite-scenario bounds only; no true-prior guarantee or interpretation beyond these values.
Required results.json reproduction: byte-identical PASS; command wall 3.759629s.
