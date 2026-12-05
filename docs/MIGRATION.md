# Migrating to TorchOED 1.0

This note is for code written against TorchOED 0.x (latest 0.10.0). It follows the rules in [API_POLICY.md](API_POLICY.md).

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
