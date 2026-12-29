# Human Gate & AI-Use Provenance — L07 (*Operations Research Letters*)

**Maturity stays M6.** Promotion to M7, arXiv deposit, and journal submission are human-only decisions (#2399).

## Human-Only Decisions Required Before Submission
- **Author list, order & corresponding author:** `[HUMAN: names, order, corresponding author, email]`
- **Affiliations & addresses:** `[HUMAN: institutional affiliations and postal addresses]`
- **CRediT authorship contribution statement:** `[HUMAN: assign CRediT roles]`
- **Competing interests & funding:** `[HUMAN: declare competing interests and grant/funding sources]`
- **Publication route, licence & fees:** `[HUMAN: confirm subscription route (no mandatory APC) vs. Gold OA, check current APC if OA, choose journal/arXiv licence]`
- **Venue confirmation & exact version approval:** `[HUMAN: confirm Operations Research Letters (vs. preserved JSPI package in papers/L07/submission/) and approve exact tex/PDF]`
- **Human verification of proofs, evidence & references:** `[HUMAN: independently verify all proofs, numerical citations, and references]`
- **Generative-AI declaration wording:** `[HUMAN: finalize Elsevier disclosure section in submission-orl/main.tex]`
- **M7 promotion, arXiv posting & submission:** `[HUMAN: execute outside automated agent workflow]`

## AI-Use Provenance
This repository was developed using automated AI agents under human Scientist direction:
- **Claude Architect** (model/version `[HUMAN: confirm]`): task specification, independent mathematical verification (`ARCHITECT VERIFICATION: PASS` in `docs/P3_GATE.md`), engineering review, and PR merges.
- **GPT Mathematician** (model/version `[HUMAN: confirm]`): proof drafts and analysis in `[Math]` Issues (`#856`, `#893`, `#894`, `#2093`, `#2106`, `#2108`, `#2123`, `#2157`, `#2163`, `#2184`, `#2213`, `#2244`, `#2261`, `#2267`, `#2332`, `#2342`).
- **Antigravity / Codex Engineer** (model/version `[HUMAN: confirm]`): implementation (`src/torchoed/solvers/maximin.py`, `interior_point.py`, `certificates/robust.py`), tests, CPU/GPU benchmark runs, literature audit, and manuscript/package drafting.
- **Uncertainties:** all floating-point certificates are conditional on Table `tab:fp-assumptions` (not outward-rounded interval arithmetic); trailing digits depend on PyTorch build; no human has yet signed off on proofs or references.
- **Human contributions:** `[HUMAN: state — this document does not claim that a human has yet verified any proof, number, or reference]`
