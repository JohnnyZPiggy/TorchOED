# Human Gate & AI-Use Provenance — L01

**Maturity stays M6.** Promotion to M7, arXiv deposit, and journal submission are human-only decisions (#2399).

## Human-Only Decisions Required Before Submission
- **Author list, order & corresponding author:** `[HUMAN: names, order, corresponding author, email]`
- **Affiliations & addresses:** `[HUMAN: institutional affiliations and postal addresses]`
- **CRediT authorship contribution statement:** `[HUMAN: assign CRediT roles]`
- **Competing interests & funding:** `[HUMAN: declare competing interests and grant/funding sources]`
- **Publication route, licence & fees:** `[HUMAN: confirm subscription route (no mandatory APC) vs. Gold OA, check current APC if OA, choose journal/arXiv licence]`
- **Venue confirmation & exact version approval:** `[HUMAN: confirm Operations Research Letters and approve exact tex/PDF]`
- **Human verification of proofs, evidence & references:** `[HUMAN: independently verify all proofs, numerical citations, and the 4 paywalled references]`
- **Generative-AI declaration wording:** `[HUMAN: finalize Elsevier disclosure section in submission/main.tex]`
- **M7 promotion, arXiv posting & submission:** `[HUMAN: execute outside automated agent workflow]`

## AI-Use Provenance
This repository was developed using automated AI agents under human Scientist direction:
- **Claude Architect** (model/version `[HUMAN: confirm]`): task specification, independent mathematical verification (`ARCHITECT VERIFICATION: PASS` in `docs/P12_GATE.md`), engineering review, and PR merges.
- **GPT Mathematician** (model/version `[HUMAN: confirm]`): proof drafts and analysis in `[Math]` Issues (`#1708`, `#1728`, `#1922`, `#2400`).
- **Antigravity / Codex Engineer** (model/version `[HUMAN: confirm]`): implementation (`src/torchoed/solvers/differentiable.py`), tests, CPU benchmark runs, literature-audit searches, and manuscript/package drafting.
- **Roles covered by AI:** mathematical reasoning/proof drafting, literature search and DOI verification, coding, numerical runs, manuscript drafting, and automated review.
- **Uncertainties:** four paywalled classical references (`robinson1980strongly`, `jittorntrum1984solution`, `shapiro1988perturbation`, `bonnans2000perturbation`) could not be opened for verbatim theorem/page verification; float64 code checks are not machine-certified proofs.
- **Human contributions:** `[HUMAN: state — this document does not claim that a human has yet verified any proof, number, or reference]`
