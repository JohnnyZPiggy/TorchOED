# Human Gate & AI-Use Provenance — L13

**Maturity stays M6.** Promotion to M7, arXiv deposit, and journal submission are human-only decisions (#2399).

## Human-Only Decisions Required Before Submission
- **Author list, order & corresponding author:** `[HUMAN: names, order, corresponding author, email]`
- **Affiliations & addresses:** `[HUMAN: institutional affiliations and postal addresses]`
- **CRediT authorship contribution statement:** `[HUMAN: assign CRediT roles]`
- **Competing interests & funding:** `[HUMAN: declare competing interests and grant/funding sources]`
- **Publication route, licence & fees:** `[HUMAN: confirm subscription route (no mandatory APC) vs. Gold OA, check current APC if OA, choose journal/arXiv licence]`
- **Venue confirmation & exact version approval:** `[HUMAN: confirm Journal of Statistical Planning and Inference and approve exact tex/PDF]`
- **Human verification of proofs, evidence & references:** `[HUMAN: independently verify all proofs, numerical citations, and references]`
- **Generative-AI declaration wording:** `[HUMAN: finalize Elsevier disclosure section in submission/main.tex]`
- **M7 promotion, arXiv posting & submission:** `[HUMAN: execute outside automated agent workflow]`

## AI-Use Provenance
This repository was developed using automated AI agents under human Scientist direction:
- **Claude Architect** (model/version `[HUMAN: confirm]`): task specification, independent mathematical verification (`ARCHITECT VERIFICATION: PASS` in `docs/P16_GATE.md`), engineering review, and PR merges.
- **GPT Mathematician** (model/version `[HUMAN: confirm]`): proof drafts and analysis in `[Math]` Issues (`#1941`, `#1946`, `#1963`).
- **Antigravity / Codex Engineer** (model/version `[HUMAN: confirm]`): implementation (`src/torchoed/causal.py`), tests, CPU workflow runs, literature-audit searches, and manuscript/package drafting.
- **Roles covered by AI:** mathematical reasoning/proof drafting, literature search and DOI/arXiv verification, coding, numerical runs, manuscript drafting, and automated review.
- **Uncertainties:** float64 evaluations of the convex lower bound are not machine-certified enclosures; quadrature/MC numbers are numerical approximations; no human has yet signed off on proofs or references.
- **Human contributions:** `[HUMAN: state — this document does not claim that a human has yet verified any proof, number, or reference]`
