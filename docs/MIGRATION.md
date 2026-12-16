# Migrating to TorchOED 1.0

This note is for code written against TorchOED 0.x (latest 0.11.0). It follows the rules in [API_POLICY.md](API_POLICY.md).

## Changes from 0.10.0 to 0.11.0

Compared via `tests/api_signatures.json` (60 → 146 frozen names) and `tests/api_return_keys.json` (74 → 146 entries); **no public name, parameter, or return key was removed**.

| Surface | Change | Kind |
|---|---|---|
| `approximate_design` | Added keyword-only parameters `method='pairwise'`, `screen_every=0`, `gram='float64'` | Additive |
| `box_certificate`, `continuous_design` | A/I `value` sign changed to `−tr(B M⁻¹)` matching `approximate_design` (#1049); certificates unchanged | Sign change |
| `torchoed.__all__` | Added 86 public exports (60 → 146) across P5–P17 | Additive |
| `tests/api_return_keys.json` | Added 72 return-key entries (74 → 146); 0 existing keys changed or removed | Additive |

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
