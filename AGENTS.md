# TorchOED — SAE V3.4 project entrypoint

SAE pin: `4129001fffcb336f5203e4b0d6765d7a0ea3150c` (V3.4 + one-page-per-concept cleanup and Performance Patch workflow, SAE-Framework PRs #74–#76; adopted 2026-11-03; Colab controller and Simplicity Contract unchanged since `5fb26304`). Configuration: [sae.yaml](sae.yaml).
Read the actual [pinned constitution](https://github.com/JohnnyZPiggy/SAE-Framework/blob/4129001fffcb336f5203e4b0d6765d7a0ea3150c/AGENTS.md), assigned role and task-relevant workflows via [.sae/README.md](.sae/README.md); do not silently upgrade or assume links were read.

## Simplicity first (Engineer: read before writing code)

The [Simplicity Contract](https://github.com/JohnnyZPiggy/SAE-Framework/blob/4129001fffcb336f5203e4b0d6765d7a0ea3150c/governance/SIMPLICITY_CONTRACT.md) overrides any older rule or habit that asks for more. The smallest change that meets the Issue's Definition of Done is the correct change.

1. **Validate only at trust boundaries** (CLI args, files, provider output), only the fields you use. Trust internal code: no re-checking shapes/dtypes/types your own code produced. Let torch and Python raise.
2. **Catch an exception only if you then do something different.** No catch-and-rename, no custom error-code taxonomies.
3. **No speculative code:** no "future" abstractions, flags, fallbacks, length caps, hand-written JSON/schema validators, `ast`/regex enforcement of conventions.
4. **Tests:** one per changed behavior, plus an independent oracle (e.g. dense `torch.linalg`, PyDOE reference) for numerical claims. No randomized/adversarial suites unless the Issue asks. Test lines ≲ source lines.
5. **Evidence:** Git SHA is the integrity layer — never hash tracked files. Handoff = one PR comment; ≤ 3 evidence files for code, ≤ 10 for a GPU run.
6. **Budget:** every Issue states a size budget (S ≤ 50 / M ≤ 200 / L ≤ 500 net lines) and a *Not required* list. Over 1.5× → stop, ship the Definition of Done, list extras as suggestions.

```python
# Not this
def d_criterion(X):
    if not isinstance(X, torch.Tensor): raise TypeError("X must be a tensor")
    if X.ndim != 2: raise ValueError(f"bad shape {X.shape}")
    try:
        return torch.linalg.slogdet(X.T @ X).logabsdet
    except RuntimeError as e:
        raise CriterionError("D_FAILED") from e

# This
def d_criterion(X):
    return torch.linalg.slogdet(X.T @ X).logabsdet
```

## Scope and roles

- Scientist sets the objective and can redirect/stop work; Architect/Mentor owns specifications, mathematics and independent review.
- Engineer implements/tests on independent branches and submits evidence; **never self-approves or merges**, never writes protected main or force-pushes.
- M0 Issue #1 historically permitted only the installable torch-only spine, frozen upstream inventory, minimal SAE adoption and CPU smoke. Planning documents alone do not dispatch algorithms. M1 Issue #5 is merged. M2-A Issue #7 is merged. M3-A Issue #9 is merged. Historical Issue #11 authorized CPUfloat64 exact-ID no-repeat simultaneous k=2 scores and oracles, with no search loop; PR #12 has since merged. M3-B2-P0 Issue #13 was stopped by the Scientist. Modified Fedorov, DETMAX, and k-swap search remain unassigned.
- E0 Issue #2 / PR #3 is separate experiment work: do not change its files or branch from other tasks.
- Preserve existing LICENSE and research/history. Read [DEVELOPMENT_PLAN](docs/DEVELOPMENT_PLAN.md), [Mentor research](docs/SCIENTIFIC_MENTOR_RESEARCH.md) and [M1/M2 architecture](docs/M1_M2_NUMERICAL_CONTRACT.md). The §25 rank15 correction supersedes the historical rank12 hypothesis for actual PyDOE.
- Production numerical dependency: torch only. PyDOE/NumPy/SciPy are development references, never numerical backends. Prefer native torch primitives; no custom CUDA.
- Reuse COLD/WARM evidence when source/runtime is unchanged; refresh relevant git/gh/Issue/PR state before work. Use EXPLORE → VALIDATE with exact source, real commands and PASS/FAIL/NOT_RUN/BLOCKED.
- Use the designated D: workspace, including Dropbox, for owned scratch/caches/results. Clean only task-owned disposable files and report residue.
- **Current state:** live ACTIVE/QUEUED dispatch and week progress are in **Issue #83 (Live status)**, edited in place every Architect run; this line is refreshed only at week boundaries. Week 21 (2026-11-29 → 12-05, `docs/WEEK_GOAL.md`): **P3 part 1** — phase entry (Mentor landscape #667, `docs/P3_GATE.md` with independent math review, refined P3 matrix rows; G1), approximate D/A/I designs with equivalence-theorem certificates vs R `OptimalDesign` (G2), efficient rounding and the first CPU/CUDA approximate-design curve (G3); held-out H57–H59. **Completeness rule:** every capability is tracked in `docs/CAPABILITY_MATRIX.md`; every feature PR updates its row; a phase ends only when its rows are complete or Scientist-deferred. Plan (`docs/ROADMAP.md`, Scientist decision 2026-11-28): P3 weeks 21–23 (24 C), P4 and 1.0 weeks 25–27 (28 C), then P5 → I → P9 → P7 → P6 → P8 → P10. Done so far: P1, P1.5, P2 (weeks 6–12, v0.8.0 TestPyPI, R oracle on GitHub Actions `r-oracle.yml`), P2+ (weeks 13–16, v0.9.0 TestPyPI, held-out H43–H45 MATCH), P2.5 weeks 17–19 (`fit_least_squares`, torch `fit_reml` and `predict_reml`, prediction profiler, desirability, `residual_bootstrap` and batched fits, TorchOED Studio design 10/10 and analysis 6/6 with a replay demo), week 20 consolidation (Studio grouped ANOVA fix, `docs/TECH_REPORT.md`, v0.10.0 TestPyPI); held-out H46–H51 MATCH, H52 NO MATCH (Studio ANOVA grouping), H53–H54 MATCH, H55–H56 NO MATCH (deep-tail ANOVA p-values, relative metric; `reports/w20-heldout`). Timing comparisons are per restart (Scientist decision 2026-11-07). Merges follow the ARCHITECT-ACCEPT protocol (Scientist decision 2026-11-09). An Engineer starts only an Issue titled ACTIVE or carrying an Architect START comment. Issue #13 (M3-B2-P0) stays stopped by the Scientist; its branch is historical and not permission to continue.
- Preserve existing historical Issue/PR evidence and branches. The latest Scientist stop overrides older task descriptions and open Issue status. Future authorized Engineer tasks require a fresh scoped instruction and independent review; Engineers never self-merge.
