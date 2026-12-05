# Pyro nmc_eig reuse facts
Python 3.14.6; torch 2.15.0+cpu; pyro-ppl 1.9.2; AMD Ryzen 7 4800H with Radeon Graphics; 1 thread; PASS; exact checks PASS.
Model: known_covariance_linear_model; float64; fixed seeds0–4; completed 45/45 rows; wall 9.417s.
|design|N|M|mean|MC SE|mean - exact|seeds within3SE|median seconds|
|---|---:|---:|---:|---:|---:|---:|---:|
|D1|100|10|1.48278379378|0.117197342279|0.384171505113|3|0.002368|
|D1|1000|31|1.15591726337|0.0199921744498|0.0573049747058|3|0.005524|
|D1|10000|100|1.12713751999|0.0111904953233|0.0285252313195|3|0.091583|
|D2|100|10|2.3766668068|0.170296830038|0.767228894361|1|0.002330|
|D2|1000|31|1.81068328054|0.0489212955646|0.201245368106|2|0.005873|
|D2|10000|100|1.6840795435|0.0149713172133|0.0746416310708|1|0.120097|
|D3|100|10|3.74805693232|0.241575714853|1.33390006367|1|0.002671|
|D3|1000|31|2.92187644685|0.0438930588176|0.507719578201|0|0.005684|
|D3|10000|100|2.6013533495|0.00831765905457|0.187196480854|0|0.117815|
Reuse facts: Apache-2.0; latest 1.9.2, 2026-10-03T18:23:45.434433Z; direct dependency count 5 (exact requirements/installed versions in results.json).
Mean error exceeds 3SE in 7/9 groups; PASS denotes import/call compatibility, not oracle agreement; no tuning.
[PyPI metadata](https://pypi.org/project/pyro-ppl/) · [Pyro NMC API](https://docs.pyro.ai/en/stable/contrib.oed.html#pyro.contrib.oed.eig.nmc_eig).
