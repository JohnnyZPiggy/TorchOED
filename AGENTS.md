# TorchOED — SAE V3.4 project entrypoint

SAE pin: `711f4a113b0b9c8cd0ffc96b74c809d0130626b2` (V3.5: kernel research and opt-in scheduled agents with role cards, SAE-Framework PRs #78–#79; adopted 2026-12-04, previous pin `4129001f` from 2026-11-03; Colab controller and Simplicity Contract unchanged since `5fb26304`). Configuration: [sae.yaml](sae.yaml).
Read the actual [pinned constitution](https://github.com/JohnnyZPiggy/SAE-Framework/blob/711f4a113b0b9c8cd0ffc96b74c809d0130626b2/AGENTS.md), assigned role and task-relevant workflows via [.sae/README.md](.sae/README.md); do not silently upgrade or assume links were read.

## Simplicity first (Engineer: read before writing code)

The [Simplicity Contract](https://github.com/JohnnyZPiggy/SAE-Framework/blob/711f4a113b0b9c8cd0ffc96b74c809d0130626b2/governance/SIMPLICITY_CONTRACT.md) overrides any older rule or habit that asks for more. The smallest change that meets the Issue's Definition of Done is the correct change.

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

## Modular architecture (Scientist decision 2026-12-09)

Read [docs/MODULAR_ARCHITECTURE.md](docs/MODULAR_ARCHITECTURE.md) for the authorized internal target layout and migration sequence. The Architect owns incremental execution, dependency mapping, task dispatch and compatibility acceptance, starting with the W24 consolidation. Review and merge the Scientist architecture decision through normal CI and dispatch real migration slices alongside disjoint research work. New algorithms enter their owning module after the relevant verified gate. Preserve existing public API, numerical evidence and torch-only core.

## Scope and roles

- Scientist sets the objective and can redirect/stop work; the Claude Architect owns specifications, task dispatch, independent mathematical verification and engineering review/merge. The GPT Mathematician solves `[Math]` Issues and has no review, approval, merge or START authority (Scientist decision 2026-12-03 16:08 CET, Issue #548).
- Engineer implements/tests on independent branches and submits evidence; **never self-approves or merges**, never writes protected main or force-pushes.
- M0 Issue #1 historically permitted only the installable torch-only spine, frozen upstream inventory, minimal SAE adoption and CPU smoke. Planning documents alone do not dispatch algorithms. M1 Issue #5 is merged. M2-A Issue #7 is merged. M3-A Issue #9 is merged. Historical Issue #11 authorized CPUfloat64 exact-ID no-repeat simultaneous k=2 scores and oracles, with no search loop; PR #12 has since merged. M3-B2-P0 Issue #13 was stopped by the Scientist. Modified Fedorov, DETMAX, and k-swap search remain unassigned.
- E0 Issue #2 / PR #3 is separate experiment work: do not change its files or branch from other tasks.
- Preserve existing LICENSE and research/history. Read [DEVELOPMENT_PLAN](docs/DEVELOPMENT_PLAN.md), [Mentor research](docs/SCIENTIFIC_MENTOR_RESEARCH.md) and [M1/M2 architecture](docs/M1_M2_NUMERICAL_CONTRACT.md). The §25 rank15 correction supersedes the historical rank12 hypothesis for actual PyDOE.
- Production numerical dependency: torch only. PyDOE/NumPy/SciPy are development references, never numerical backends. Prefer native torch primitives; no custom CUDA.
- Reuse COLD/WARM evidence when source/runtime is unchanged; refresh relevant git/gh/Issue/PR state before work. Use EXPLORE → VALIDATE with exact source, real commands and PASS/FAIL/NOT_RUN/BLOCKED.
- Use the designated D: workspace, including Dropbox, for owned scratch/caches/results. Clean only task-owned disposable files and report residue.
- **Current state:** live dispatch and measured progress are in **Issue #83 (Live status)**, edited in place every Architect run. **Single flagship (Scientist decision 2026-12-31, relayed by the SCIENTIST DELEGATE, Issue #2399, 22:20 UTC):** all stand-alone L01–L17 manuscripts, journal packages, venue targeting, editorial E1–E7 and the independent P8/L04, P8/L05, P13/L08 and P15/L10 research queues with their `[Math]` Issues are PARKED (history, branches and verified results preserved; not completed). The former `papers/` tree is archived unchanged as internal technical reports in `report/` (index `report/README.md`; experiment evidence stays in `reports/`). The only development objective is **L18 — TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design**, workspace `paper/`; next milestone: the Architect's outline and claim–evidence map, then section-by-section drafting. A new experiment or verification enters only for an explicitly identified flagship claim that existing evidence cannot support. Week 27 (`docs/WEEK_GOAL.md`) is superseded; held-out H73–H74 stay frozen (run once as-is at week end); no GPU campaign; at most 3 STARTed tasks; the 0.12.0 candidate (`b90d21e6`) stays parked (no tag or upload); M7, authorship, arXiv, venue and submission remain human Scientist gates. Prior phases and roadmap: `docs/CAPABILITY_MATRIX.md`, `docs/ROADMAP.md`. Scientist stop/redirect signals and ARCHITECT-ACCEPT protocol remain binding. Issue#13 stays stopped.
- Preserve existing historical Issue/PR evidence and branches. The latest Scientist stop overrides older task descriptions and open Issue status. Future authorized Engineer tasks require a fresh scoped instruction and independent review; Engineers never self-merge.
