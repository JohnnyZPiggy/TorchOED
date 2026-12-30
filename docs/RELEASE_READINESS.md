# M5-A release-readiness audit

The table below is updated to 0.9.0 at `b4e5c2ddff308aec916d72750ed9901ca922bfa2`; the M5-A text and base/SAE lines are historical.

Base: `67921b7d9c1a65e82d16f7768ae8672e69e3c3e0`.
SAE: `d84942e4890d9837ae0e6cbb379b85c3a95aba84`.
This is a gap checklist, not release approval. Alpha 0.1.0 has an experimental API.

| Area | Evidence/status | Remaining gap |
|---|---|---|
| Installation/packaging | VERIFIED historically: editable, wheel and outside-checkout import in [M3-B1 evidence](../reports/m3b1/ENGINEER_HANDOFF.md); src/ layout, setuptools >=77, Python >=3.11, torch >=2.0 metadata inspected at historical base | Fresh install/build NOT_RUN in M5-A; dependency environments were nonhermetic. Minimum Python/torch and clean offline/network installs not certified. |
| License | VERIFIED by inspection: root MIT license, project metadata agrees | Distribution license inclusion relies on historical wheel evidence, not a fresh build here. |
| Support matrix | CPU-only [CI matrix](../.github/workflows/ci.yml): Linux + Windows × Python 3.11/3.13, macOS × Python 3.13, clean wheel/sdist, `min-torch` (Python 3.11, torch 2.2.0 CPU), and `docs`. [Metadata](../pyproject.toml): Python >=3.11, torch >=2.2. | Other Python/torch combinations and GPU/TPU are not certified. M3 requires CPU float64. |
| API/contracts | VERIFIED by inspection: 42 root exports in [torchoed.__all__](../src/torchoed/__init__.py); M1/M2/M3 contracts linked in README | Experimental stability; inline annotations/stubs and static type-check acceptance are absent. No broad PyDOE compatibility. |
| Regression coverage | CPU-only CI as in the support-matrix row above ([see badge](../README.md)) | Acceptance is limited to the current CPU suite, not exact or global optimality. |
| Usability | README describes all merged milestones; one tiny existing-API example with assertions | See PR ENGINEER_HANDOFF for exact tested SHA, real smoke output and current result. |
| Release process | Tags `v0.7.0`/`v0.8.0`/`v0.9.0` and TestPyPI publications through [testpypi.yml](../.github/workflows/testpypi.yml); latest evidence in [#518](https://github.com/JohnnyZPiggy/TorchOED/issues/518). Real PyPI: NOT_RUN. | Real PyPI and the GitHub Release remain Scientist-gated; no release authorized here. |

## Reproduction and boundaries

From an installed source checkout: `python examples/cpu_quickstart.py`.
It is a documentation smoke with tiny CPU tensors, not a benchmark, new oracle
campaign or optimality claim. It checks a literal determinant and status/gain
sentinels; two-swap scoring never selects/applies a move.

Reuse historical reports without rewriting them or treating their checksums as
current-doc hashes. Issue #11 is complete; Issue #13 and its probes remain
STOPPED_BY_SCIENTIST. No GPU, Colab, new algorithm, dependency, version change or
self-merge is part of M5-A. Full diff and bounded command evidence are attached
to the single M5-A Draft PR's ENGINEER_HANDOFF.

[M5-A bounded validation handoff](../reports/m5a/ENGINEER_HANDOFF.md).

## Current TestPyPI rehearsal: 0.9.0

[Issue #518](https://github.com/JohnnyZPiggy/TorchOED/issues/518) records G3 4/4: tag `v0.9.0` on `ac666ee`; [TestPyPI run 44881722587](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/44881722587) succeeded; [green main CI run 44870365554](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/44870365554) includes macOS. The clean-venv TestPyPI install passed 42/42 exports, the quick start and 26/26 industrial-guide blocks. Versions 0.7.0 and 0.8.0 were earlier rehearsals ([#356](https://github.com/JohnnyZPiggy/TorchOED/issues/356) records 0.8.0). The API remains experimental; real PyPI and the GitHub Release remain Scientist-gated under the checklist below.

## Real PyPI checklist (Scientist)

1. Register a pending trusted publisher on pypi.org for project `torchoed`, owner `JohnnyZPiggy`, repository `TorchOED`; choose and record the workflow filename and environment name.
2. After that setup is confirmed, the Engineer adds a `pypi` publishing job/environment mirroring `.github/workflows/testpypi.yml`, using those exact publisher names and the production endpoint. This Issue adds no publishing job.
3. The Engineer creates the tag for the version the Scientist names (currently 0.9.0) and the GitHub Release only after an explicit Scientist instruction; neither is authorized by this checklist.
4. After an authorized upload, create a fresh venv, install CPU torch, install the version the Scientist names (currently 0.9.0) with `python -m pip install --no-deps torchoed==<version>` from pypi.org, and verify `python -c "import torchoed; print(torchoed.__version__)"` prints that version outside the checkout.

TestPyPI publication is a separate rehearsal; it does not grant production publication approval.

## 0.11.0 candidate

- **Base SHA:** `e1cb0a01c501b86a166079c1cceb0e8f3fcab2ff` (green `main` CPU CI run [49732075573](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/49732075573); PR CI on this candidate PR).
- **Root API diff vs `v0.10.0` (`ec4788e`):** `56 → 146` exports (`+90` added, `0` removed); signature and return-key snapshots introduced after `0.10.0` (#1860), all 60 pre-existing signature entries unchanged.
- **Artifacts:** `torchoed-0.11.0-py3-none-any.whl` (223 313 B) and `torchoed-0.11.0.tar.gz` (195 360 B) built cleanly via `setuptools.build_meta`.
- **Clean-venv install outside checkout:** installed local wheel (`--no-deps` with CPU `torch 2.15.0+cpu`, Python 3.14.6); verified `torchoed.__version__ == "0.11.0"`, `len(torchoed.__all__) == 146` (all 146 names frozen in `tests/test_public_api.py` and `tests/api_signatures.json`), `examples/cpu_quickstart.py` PASS, and quadratic D-optimal doc snippet PASS (`efficiency_bound = 0.9999999996`).
- **Tag / upload:** none (Scientist-gated; README and website badges remain at `0.10.0`).
- **Blockers before 1.0:**
  1. Production PyPI trusted-publisher setup and release authorization (Scientist checklist above).
  2. Public submodule API policy and signature freeze ([#1976](https://github.com/JohnnyZPiggy/TorchOED/issues/1976)).
  3. Default-solver evidence merged: maximin `interior` (#1984) and Kiefer Φ_q `away` 14/14 vs multiplicative 9/14 (#1985); default change #1991 merged.
  4. Hosted Studio deployment decision (open P4 item).

## 0.12.0 candidate

- **Base SHA:** `f160798ba2bab0153da1afaf570970a025072137` (previous fully green `main` CPU CI run [52624902261](https://github.com/JohnnyZPiggy/TorchOED/actions/runs/52624902261) on `42a0f52a`; `f160798b` non-macOS jobs green, macOS cancelled in queue; PR CI on this candidate PR).
- **Root API diff vs 0.11.0 candidate (`17cd34c5e22ffadea0f920507aec5adc96f34d22`, PR #1980):** `146 → 146` exports (`0` added, `0` removed); `5` root signature changes (`4` additive keyword-only additions in `box_a_bound`, `box_affine_bound`, `box_maximin_design`, `maximin_design`; `1` default-value change in `kiefer_design(method="away")`, PR #2005; `0` parameter removals).
- **Artifacts:** `torchoed-0.12.0-py3-none-any.whl` (262 780 B) and `torchoed-0.12.0.tar.gz` (498 750 B) built cleanly via `python -m build` (`setuptools.build_meta`).
- **Clean-venv install outside checkout:** Windows AMD Ryzen 7 4800H, Python 3.14.6, `torch 2.16.0+cpu` (no NumPy); installed local wheel via `pip install --no-deps torchoed-0.12.0-py3-none-any.whl` + CPU `torch`; `python -c "import torchoed; print(torchoed.__version__, len(torchoed.__all__))"` → `0.12.0 146`; README quickstart (`optimal_design` 7-run quadratic D-optimal) PASS (`ids = [0, 6, 2, 3, 4, 7, 8]`, `efficiency_lower_bound = 0.9453497570190122`); `examples/cpu_quickstart.py` PASS.
- **Tag / upload:** none (Scientist-gated; README and website badges remain unchanged).
- **Blockers before 1.0:**
  1. Production PyPI trusted-publisher setup and release authorization (Scientist checklist above).
  2. Public submodule API policy and signature freeze (#1976): **closed** by PR #2006 (`b8f24b9`, `tests/api_submodule_signatures.json`).
  3. Default-solver evidence and switch: **closed** (maximin `interior` #1984, Kiefer Φ_q `away` #1985, `kiefer_design` default switch PR #2005 `b4144573`).
  4. Hosted Studio deployment decision (open P4 item).
