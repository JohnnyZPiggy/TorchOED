# Submission Checklist — L12 (*Physics Letters A*)

## 1. Journal & Formatting Checks (checked 2026-12-29 UTC)
- **Journal:** *Physics Letters A* (Elsevier; Letter / short communication in quantum information / mathematical physics).
- **Guide for Authors URL:** https://www.sciencedirect.com/journal/physics-letters-a/publish/guide-for-authors (checked 2026-12-29 UTC).
- **Limits stated in Guide for Authors:**
  - **Article type & length:** Original Research / short communication ("Your Paper Your Way"; no rigid publisher page cap; typical 3,000–6,000 words). **Project target** (not an asserted publisher limit): ~5–7 journal pages.
  - **Abstract:** single-paragraph unstructured, ≤ 250 words (191 words in `submission/main.tex`).
  - **Keywords:** 4–6 keywords (6 included in `submission/main.tex`).
  - **Highlights:** mandatory; 3–5 bullets, ≤ 85 characters each (no claim stronger than the paper):
    - *Finite-shot Bayes-risk enclosure L(n) <= R(n) <= U(n) for single-qubit POVMs.* (77 chars)
    - *Exact-arithmetic supporting-plane bound on integer-shot allocation excess risk.* (79 chars)
    - *N = 1 counterexample (8/25 < 26/81) shows continuous min U is not an integer bound.* (83 chars)
    - *Float64 midpoint-quadrature outputs are approximations, not machine enclosures.* (79 chars)
- **Editorial risk (Q4′):** Significance for *Physics Letters A* is an editorial risk; venue confirmation (PLA; PRA Letter only as a human-selected fallback if significance fits) is a human-only decision in `HUMAN_GATE.md`.
- **LaTeX class:** `elsarticle` (`\documentclass[preprint,12pt]{elsarticle}`, `\bibliographystyle{elsarticle-num}`).
- **Measured page counts:**
  - `papers/L12/submission/main.pdf` (`[preprint,12pt]`): **8 pages** (0 undefined refs/citations, 0 overfull boxes > 5pt).
  - Published-page estimate (`[final,5p,times,twocolumn]` test build): **4 pages** (concise Letter length, within ~5–7 pp project target; 0 undefined, 0 overfull > 5pt).
  - Full technical version `papers/L12/main.pdf`: **8 pages** (unchanged from M6 revision `f3dc1329`; supplementary technical version).

## 2. Publication Route, Preprint & Generative-AI Policy (checked 2026-12-29 UTC)
- **APC / Subscription route:** Hybrid journal (checked https://www.sciencedirect.com/journal/physics-letters-a on 2026-12-29 UTC). **Preferred:** traditional subscription route (no mandatory APC). Optional Gold Open Access requires an APC (`[HUMAN: check current APC on the journal's open-access page]`); institutional agreements/waivers may apply.
- **Preprint / arXiv policy:** Elsevier permits posting unreviewed preprints on arXiv prior to or during submission and updating with the Accepted Manuscript (not the publisher PDF) after acceptance, linking via DOI.
- **Generative-AI policy:** Checked https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals on 2026-12-29 UTC. Brief quote: *"During the preparation of this work, the author(s) used [NAME OF TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article."* Draft disclosure with `[HUMAN: ...]` blanks included in `submission/main.tex`.

## 3. arXiv-Readiness Checklist (do not upload or archive into repo)
- **Files (full technical version):** `papers/L12/main.tex`, `papers/L12/references.bib` (plus `.bbl` if required).
- **Archive command (run outside repo):** `tar -czf l12_arxiv.tar.gz -C papers/L12 main.tex references.bib`
- **arXiv licence:** `[HUMAN: select CC BY 4.0 / arXiv non-exclusive licence]`

## 4. References Check (19 entries cited by `submission/main.tex`; verified in M6 `papers/L12/AUDIT.md` & `REVIEW_RESPONSE.md` Q6)
All 19 entries in `papers/L12/references.bib` are cited by `submission/main.tex` and verified against Crossref/publisher/arXiv metadata: `helstrom1976quantum`, `braunstein1994statistical`, `paris2009quantum`, `liu2020quantum`, `gill2000state`, `blume2010optimal`, `huszar2012adaptive`, `granade2012robust`, `mahler2013adaptive`, `granade2016practical`, `struchalin2016experimental`, `gill1995applications`, `kiefer1960equivalence`, `pukelsheim2006optimal`, `personick1971application`, `rubio2020bayesian`, `lu2016quantum`, `nunn2010optimal` (author order Nunn, Smith, Puentes, Walmsley, Lundeen), `jones2016bayes`.

## 5. Final-Review Table (Base SHA `ecb8040a`; Head SHA in PR `ENGINEER_HANDOFF`)
| Item | Status | Location | Summary |
|---|---|---|---|
| **Q1′** | PASS | `papers/L12/submission/main.tex` | `elsarticle` (`[preprint,12pt]` 8 pp; `[final,5p,times,twocolumn]` 4 pp), `\bibliography{../references}`, 143 lines (≤ 350), 0 undef, 0 overfull > 5pt. |
| **Q2** | PASS | `submission/main.tex:34,47,53-91` | Leads with `thm:enclosure` + `thm:cert`; classical POVM/SLD/van Trees/Nunn et al./Jones et al. stated as prior work; audit-scoped novelty wording. |
| **Q3** | PASS | `submission/main.tex:34,47,93-101,134` | Fixed noisy binary single-qubit POVMs, $\pi_\alpha$ ($\alpha>1$), exact arithmetic, $N=1$ counterexample ($8/25 < 26/81$), float64/midpoint non-rigorous caveat, loose bounds, no quantum-advantage claim (grep verified). |
| **Q4′** | PASS | `CHECKLIST.md:15`; `HUMAN_GATE.md:11` | Explicitly notes PLA significance editorial risk and lists PLA (with PRA Letter only as human-selected fallback) as a human decision. |
| **Q5′** | PASS | `CHECKLIST.md`, `cover_letter_draft.md`, `HUMAN_GATE.md`, `REPRODUCIBILITY.md` | Elsevier AI policy, subscription route, `[HUMAN: check]` APC, preprint policy, 19 verified refs, AI-use provenance, and `[HUMAN: state]` human contributions. |
