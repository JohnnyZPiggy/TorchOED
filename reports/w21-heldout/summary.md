# W21 frozen H57–H59

R run 46993109992; R version 4.5.2 (2025-10-31); OptimalDesign 1.0.1; Python 3.14.6; torch 2.15.0+cpu.
Default R od_REX and TorchOED approximate_design settings; H59 B=F.T@F/27; shared torch float64 information-matrix metrics; MATCH iff metric >= 1-1e-6.
One frozen input export and one R dispatch; no tuning, substitute calls or scientific reruns.

H57: {"criterion": "D", "R_call": "od_REX(Fx, crit=\"D\")", "metric": 1.000000000000004, "verdict": "MATCH", "efficiency_bound": 0.99999999903216, "iterations": 50, "weights": {"torch": {"sum": 0.9999999999999999, "minimum": 0.0, "check": true}, "R": {"sum": 1.0, "minimum": 0.0, "check": true}}}
H58: {"criterion": "A", "R_call": "od_REX(Fx, crit=\"A\")", "metric": 1.000000000014615, "verdict": "MATCH", "efficiency_bound": 0.9999999990113069, "iterations": 868, "weights": {"torch": {"sum": 1.0000000000000004, "minimum": 0.0, "check": true}, "R": {"sum": 1.0000000000000004, "minimum": 0.0, "check": true}}}
H59: {"criterion": "I", "R_call": "od_REX(Fx, crit=\"I\")", "metric": 1.0000000000000004, "verdict": "MATCH", "efficiency_bound": 0.9999999990281901, "iterations": 319, "weights": {"torch": {"sum": 1.0, "minimum": 0.0, "check": true}, "R": {"sum": 1.0, "minimum": 0.0, "check": true}}}

Required reproduction: `python reports/w21-heldout/run.py`; results.json byte-identical PASS; command wall 3.697550s.
Source/main: 17fbc275e7f0bfbca4d0947bc0fbdd365762cb5c; R dispatch branch source: 45ffda55fccce0dc79514dbd7286e8854f4474db.
Six weight checks PASS: both sides nonnegative, sums within 1e-9. No source, tests, workflow, tools or docs edits.
