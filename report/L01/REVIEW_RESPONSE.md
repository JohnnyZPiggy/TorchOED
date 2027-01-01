# L01 M6 Technical Revision — Review Response (#2429)

Source review: Scientist-delegate technical review on [#2399](https://github.com/JohnnyZPiggy/TorchOED/issues/2399#issuecomment-8158111780) (cycle `2026-12-28T16:00Z`), Architect verification PASS.

| Item | Status | Summary of change | Changed files & line numbers |
|---|---|---|---|
| **F1** | PASS | Inserted byte-identical gate erratum §248(e) immediately after §248(d) without modifying (c) or (d). | `docs/P12_GATE.md@L13` |
| **R1** | PASS | Defined $T \in \mathbb{R}^{p(p+1)/2 \times |S|}$ and $\sigma_{\min}(T) := \min_{\|v\|_2=1}\|Tv\|_2$; replaced "$\sigma_{\min}(T) > 0$" by full column rank $|S|$ ($|S| \le p(p+1)/2$), noting equivalence to linear independence of $\{A_i : i \in S\}$; added Remark `rem:full-col-rank` with the wide-$T$ counterexample ($T T^\top$ eigenvalues $8,4,4$, thin-SVD min $2$, $R=0$, two optima) and reference to `d_optimal_layer` (`src/torchoed/solvers/differentiable.py` L56). | `papers/L01/main.tex@L70-L80,L85-L87`; `papers/L01/README.md@L11` |
| **R2** | PASS | Defined $R$ as the RHS of (`eq:cert-margin`), updated Theorem `thm:cert`(b) to state $\|w_S^* - w_S\|_2 \le R$ and $\|w^* - w\|_2 \le (R^2 + \|w_{S^c}\|_2^2)^{1/2}$, and completed the proof sketch with both the margin inequality $w_i^* \ge w_i - R > 0$ and uniqueness via $T(w_S^* - v_S^*) = 0$. | `papers/L01/main.tex@L75-L78,L81-L83` |
| **R3** | PASS | Positioned non-support elimination ($d_i(w^*) \le d_i(w)/a < p$) explicitly in the spirit of Pronzato (2003) and Harman & Pronzato (2007) (not claimed as new, nor claimed to dominate them) in the contribution list and Related Work; isolated H1's contribution to the exact-support and uniqueness margin. | `papers/L01/main.tex@L40,L182` |
| **R4** | PASS | Stated explicitly in Theorem `thm:cert`'s lead-in and Limitations (1) that Theorem `thm:cert` is in exact arithmetic and `certified=True` in float64 is an observation rather than a machine proof (no outward rounding). | `papers/L01/main.tex@L68,L185` |
| **R5** | PASS | Cited `reports/p12-layer-demo/summary.md@L5` to state that column scaling for nonzero $\theta$ leaves certified support and optimal weights invariant, making the demo a gradient/smoke check rather than evidence of a changing support. | `papers/L01/main.tex@L151` |
| **R6** | PASS | Kept all four `implicit` rows in Table `tab:implicit-vs-unrolled`, replaced the two selected unrolled rows by a summary quoting `"2.02e-08 to 2.88 for measured unrolled rows"` across 9 measured and 3 skipped unrolled rows (noting 1000 and 10000 steps reach $2.02143\times 10^{-8}$ at $m=50, p=3$), and noted that the central-difference reference uses fresh approximate designs (not exact ground truth). | `papers/L01/main.tex@L156-L172`; `papers/L01/README.md@L35` |
| **R7** | PASS | Replaced stale Limitation (4) with the accepted L02 overlap audit outcome (`papers/L02/AUDIT.md`, decision `NARROW`, PR #2421, commit `5c6b5d84`): L02 drops §248, assigned to L01, so the two papers share no central claim. | `papers/L01/main.tex@L188` |
| **R8** | PASS | Verified $a^2 - 1 = 2h(t) + h(t)^2 = O(t^2)$, so $(1-s)z(a^2-1)$ and $t^2 z(s-z)$ are $O(t^2)$ uniformly on the compact triangle $\{0 \le z \le s \le 1\}$; added the uniform convergence to $(1-s)s$ (unique maximizer $s=1/2$) giving $s \to 1/2$ in Proposition `prop:counterexample`'s proof sketch. | `papers/L01/main.tex@L97` |

## Journal package (#2399, 2026-12-28)

| Item | Status | Location | Justification |
|---|---|---|---|
| **O1** | PASS | `papers/L01/submission/main.tex:58-120` | Full proofs of Theorem `thm:cert` (incl. Remark `rem:full-col-rank`) and Proposition `prop:counterexample`, identical in meaning to the full version. |
| **O2** | PASS | `papers/L01/submission/main.tex:46,124` | Classical KKT/critical-cone sensitivity and (LI) one-sided derivative cited without theorem numbers (`robinson1980strongly`, `jittorntrum1984solution`, `shapiro1988perturbation`, `bonnans2000perturbation`, `dontchev2009implicit`); §278(c),(d) condensed to a short caveat. |
| **O3** | PASS | `papers/L01/submission/main.tex:44` | Dedicated paragraph states what Pronzato (2003) and Harman & Pronzato (2007) do and what Theorem `thm:cert` adds (exact support, uniqueness, $w$-distance bounds) without claiming elimination as new or dominant. |
| **O4** | PASS | `papers/L01/submission/main.tex:56,148`; `papers/L01/main.tex:40-41` | Grep audit clean: float64 `certified=True` is stated as an empirical observation (no machine proof, no speed/scaling claim) and novelty uses audit-scoped wording. |
| **O5** | PASS | `papers/L01/submission/main.tex:127-145` | Table `tab:implicit-vs-unrolled` and degenerate-test summary copied verbatim from the M6 revision with `% src:` lines and no new numbers. |
| **O6** | PASS | `papers/L01/submission/{CHECKLIST,REPRODUCIBILITY,HUMAN_GATE,cover_letter_draft}.md` | Dated 2026-12-28 UTC ORL/Elsevier checks, subscription route + `[HUMAN]` APC blank, Elsevier AI policy and draft declaration, Crossref DOI audit, and AI-use provenance. |
