# Migrating to TorchOED 1.0

This note is for code written against TorchOED 0.x (latest 0.12.0). It follows the rules in [API_POLICY.md](API_POLICY.md).

## Changes from 0.11.0 to 0.12.0

Compared against the 0.11.0 candidate merge commit `17cd34c5e22ffadea0f920507aec5adc96f34d22` (PR #1980, 2026-12-16): **`torchoed.__all__` 146 → 146 (0 added, 0 removed)**; **5** root-level public functions changed signature (**4** purely additive keyword-only parameter additions, **1** non-additive default-value change, **0** parameter removals). Public submodule signatures (`torchoed.causal`, `causal_budget`, `causal_confounding`, `quantum`) are now frozen separately in `tests/api_submodule_signatures.json` (PR #2006).

| Surface | Change | Kind |
|---|---|---|
| `torchoed.__all__` | 146 → 146 exports (0 added, 0 removed) | Unchanged |
| `box_a_bound` | Added keyword-only parameters `second_order=False`, `hessian_metric=None`, `tangent_dual=False`, `hessians0=None`, `hessian_lipschitz=None` (PRs #2042, #2044, #2189) | Additive |
| `box_affine_bound` | Added keyword-only parameters `hessians0=None`, `hessian_lipschitz=None` (PR #2217) | Additive |
| `box_maximin_design` | Added keyword-only parameters `hessians_center=None`, `hessian_lipschitz=None` (PRs #2201, #2217) | Additive |
| `maximin_design` | Added keyword-only parameters `scan='float64'`, `screen=False` (PRs #2098, #2111) | Additive |
| `kiefer_design` | Keyword-only `method` default changed from `'multiplicative'` to `'away'` (PR #2005, per #1975); pass `method="multiplicative"` for the 0.11.0 default | Default change (non-additive) |

## Changes from 0.10.0 to 0.11.0

Compared against tag `v0.10.0` (`ec4788e`, 56 root exports in `torchoed.__all__`): **56 → 146 (+90 added, 0 removed)**; no public name, parameter, or return key was removed.

| Surface | Change | Kind |
|---|---|---|
| `torchoed.__all__` | Added 90 public exports (56 → 146) across P5–P17, including `approximate_design`, `efficient_rounding`, `round_and_polish`, `distinct_d_efficiency_bound` | Additive |
| `box_certificate`, `continuous_design` | New since 0.10.0; A/I `value` sign set to `−tr(B M⁻¹)` matching `approximate_design` (#1049); certificates unchanged | New export / sign note |
| API snapshots (`tests/api_signatures.json`, `tests/api_return_keys.json`) | Signature and return-key snapshots introduced after 0.10.0 (#1860); all 60 pre-existing signature entries unchanged, now covering all 146 exports | Additive |
| `kiefer_design` | Default `method` `"multiplicative"` → `"away"` (#1975: 14/14 vs 9/14 frozen calls reach tol); pass `method="multiplicative"` for the old behaviour | Default change |

## What changes at 1.0

Nothing is removed or renamed. As of 0.10.0 no public name, parameter or returned key has been deprecated, so code that runs on 0.10.0 without warnings runs unchanged on 1.0.

From 1.0 on, the public API is frozen by three tests:

- names: `tests/test_public_api.py` (every name in `torchoed.__all__`);
- signatures: `tests/test_api_signatures.py` with `tests/api_signatures.json`;
- return kinds and dict keys: `tests/test_api_return_keys.py` with `tests/api_return_keys.json`.

## Checklist for 0.x code

1. Import only names in `torchoed.__all__`. Names starting with `_`, private modules and undocumented dict keys are not public and may change in any release.
2. Run your code once with `python -W error::FutureWarning`. Any deprecation added before 1.0 then fails loudly and names its replacement.
3. Read the CHANGELOG entries between your version and 1.0. A numerical result that changed because of a bug fix is listed there with the old and new behaviour.
4. Check the supported versions: Python ≥ 3.11 and PyTorch ≥ 2.2, as declared in `pyproject.toml` and tested by the CI matrix.

## After 1.0

Minor releases (1.x.0) only add names, keyword parameters with defaults and returned keys. A removal happens only in a major release, after a `FutureWarning` that lasts at least two minor releases and at least 90 days.
