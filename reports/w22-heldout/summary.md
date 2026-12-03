# W22 frozen held-out H60–H62

R run 47139667301, source bdf760fb9ae3d7e3772c54bcf9322de2282ed622, R version 4.5.2 (2025-10-31), OptimalDesign 1.0.1; Python 3.14.6, torch 2.15.0+cpu.
Default TorchOED and R settings, one combined R dispatch for H60/H61; H62 exact oracle only. MATCH iff metric>=1-1e-6.

H60: {"metric": 1.0, "verdict": "MATCH", "value": -3.2169236529220893, "efficiency_bound": 1.0000000000000002, "iterations": 0, "weight_checks": {"torch": {"sum": 1.0, "minimum": 0.0, "nonnegative": true, "check": true}, "R": {"sum": 1.0, "minimum": 0.0, "nonnegative": true, "check": true}}, "reference": "od_REX(Fx, crit=\"D\")"}
H61: {"metric": 0.9999999999999998, "verdict": "MATCH", "value": -2.783035671488808, "efficiency_bound": 0.9999999999999998, "iterations": 141, "weight_checks": {"torch": {"sum": 0.9999999999999999, "minimum": 0.0, "nonnegative": true, "check": true}, "R": {"sum": 1.0, "minimum": 0.0, "nonnegative": true, "check": true}}, "reference": "od_REX(Fx, crit=\"D\")"}
H62: {"metric": 1.0, "verdict": "MATCH", "value": -5.625, "efficiency_bound": 0.9999999999999997, "iterations": 1, "weight_checks": {"torch": {"sum": 1.0, "minimum": 0.3333333333333333, "nonnegative": true, "check": true}, "exact": {"sum": 1.0, "minimum": 0.3333333333333333, "nonnegative": true, "check": true}}, "reference": "exact C*=45/8"}
No tuning,extra cases or scientific rerun. Required default-script reproduction uses committed inputs and the same defaults; command wall time is printed.

Required reproduction: `python reports/w22-heldout/run.py`; results.json byte-identical PASS; command wall 5.611251s.
