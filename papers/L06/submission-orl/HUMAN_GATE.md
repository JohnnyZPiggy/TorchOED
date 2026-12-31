# Human Gate & AI-Use Provenance — L06 (*Operations Research Letters*)

**Maturity stays M6.** Promotion to M7, arXiv deposit, and journal submission are human-only decisions (#2399, #2549).

## Human-Only Decisions Required Before Submission
- **Author list, order & corresponding author:** `[HUMAN: names, order, corresponding author, email]`
- **Affiliations & addresses:** `[HUMAN: institutional affiliations and postal addresses]`
- **CRediT authorship contribution statement:** `[HUMAN: assign CRediT roles]`
- **Competing interests & funding:** `[HUMAN: declare competing interests and grant/funding sources]`
- **Publication route, licence & fees:** `[HUMAN: confirm subscription route (no mandatory APC) vs. Gold OA, check current APC if OA, choose journal/arXiv licence]`
- **Venue confirmation & exact version approval:** `[HUMAN: confirm Operations Research Letters and approve exact tex/PDF]`
- **Human verification of proofs, evidence & references:** `[HUMAN: independently verify all proofs, numerical citations, and references]`
- **Generative-AI declaration wording:** `[HUMAN: finalize Elsevier disclosure section in submission-orl/main.tex]`
- **M7 promotion, arXiv posting & submission:** `[HUMAN: execute outside automated agent workflow]`

## AI-Use Provenance
This repository was developed using automated AI agents under human Scientist direction:
- **Claude Architect** (model/version `[HUMAN: confirm]`): task specification, independent mathematical verification (`ARCHITECT VERIFICATION: PASS` in `docs/P9_GATE.md` §215, §285, §289, §313), engineering review, and PR merges.
- **GPT Mathematician** (model/version `[HUMAN: confirm]`): proof drafts and analysis in `[Math]` Issues (including `#2031` for §289).
- **Antigravity / Codex Engineer** (model/version `[HUMAN: confirm]`): implementation (`src/torchoed/certificates/robust.py`, `src/torchoed/solvers/maximin.py`), unit/oracle tests, literature audit (`papers/L06/AUDIT.md`), M6 technical review (`papers/L06/REVIEW_RESPONSE.md`), and manuscript/package drafting.
- **Uncertainties:** all float64 numerical observations are conditional (not outward-rounded interval enclosures; grid-sampled $H \times 1.01$ in §289(e)); code uses numerical support proxy $w_i > 10^{-9}$; general-$d$ §313 $Q_{\min}$ is untested; no human has yet signed off on proofs, numbers, or references.
- **Human contributions:** `[HUMAN: state — this document does not claim that a human has yet verified any proof, number, or reference]`
