# API stability policy

This policy applies from 1.0. Until then the same rules apply to minor releases (0.x → 0.x+1), with one deprecation release as the minimum notice.

## Public API

The public API is every name in `torchoed.__all__`, its parameters (name, kind, order, default) and the documented keys of returned dicts. Names starting with `_`, private modules, and undocumented dict keys are not public.

The names are frozen by `tests/test_public_api.py`, the signatures by `tests/test_api_signatures.py` with `tests/api_signatures.json`, and the return kinds and dict keys of every public name by `tests/test_api_return_keys.py` with `tests/api_return_keys.json`: a committed key may not disappear, and a new name or key is added to the JSON in the pull request that adds it. Regenerating either JSON is a deliberate API change and must be justified in the pull request.

The submodules `torchoed.causal`, `torchoed.causal_budget`, `torchoed.causal_confounding` and `torchoed.quantum` are public. Their public functions (names without a leading underscore defined in the module) follow the same semver and deprecation rules as top-level exports; `tests/test_api_submodules.py` freezes their signatures.

## Versioning

TorchOED follows Semantic Versioning 2.0.0.

- **Patch** (1.0.x): bug fixes and documentation. No public API change.
- **Minor** (1.x.0): new names, new keyword parameters with defaults, new returned keys. Existing calls keep working.
- **Major** (x.0.0): removals and incompatible changes, each deprecated first.

A numerical result that changes because of a bug fix is a fix, not a break; the CHANGELOG states the old and new behaviour.

## Deprecation

1. A deprecated name, parameter or key keeps working for at least two minor releases and at least 90 days.
2. It warns on use with `warnings.warn("<name> is deprecated since <version> and will be removed in <version>; use <replacement>", FutureWarning, stacklevel=2)`.
3. The CHANGELOG lists it under **Deprecated** in the release that adds the warning and under **Removed** in the release that removes it.
4. `website/api.md` marks it "deprecated since <version>" and names the replacement.

## Supported versions

The CI matrix (`.github/workflows/ci.yml`) defines the supported Python, PyTorch and operating systems. Dropping a Python version is a minor-release change announced in the CHANGELOG.

## Migration

Code written for 0.x: see [MIGRATION.md](MIGRATION.md).

## Provisional submodule APIs

This policy covers `torchoed.__all__` only. Functions documented in a user guide but not exported in `torchoed.__all__` are **provisional**: they may change in a minor release with a CHANGELOG entry and without the deprecation period, until they are exported in `torchoed.__all__`. Current provisional modules:

- `torchoed.causal`
- `torchoed.quantum`
- `torchoed.selection`
- `torchoed.solvers.compound`
- `torchoed.criteria.decision`
