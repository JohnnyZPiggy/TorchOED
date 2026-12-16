# P9 / I1 A-Maximin Boxes with §285 (#2010)

| k | R | §215 `l_a` | §285 `L_A` (opt Z) | §285 `L_A` (Z=w) | true inf (20,001 grid) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.225000 | -inf | -inf | -inf | -0.144440 |
| 2 | 0.112500 | -inf | -inf | -inf | -0.082438 |
| 3 | 0.056250 | -inf | -6.135475 | -6.142250 | -0.071129 |
| 4 | 0.028125 | -2.231307 | -0.547688 | -0.621747 | -0.068605 |
| 5 | 0.014062 | -0.796004 | -0.225077 | -0.301857 | -0.067966 |
| 6 | 0.007031 | -0.407240 | -0.133384 | -0.211399 | -0.067783 |
| 7 | 0.003516 | -0.231373 | -0.097847 | -0.176452 | -0.067734 |
| 8 | 0.001758 | -0.148179 | -0.082153 | -0.161045 | -0.067713 |
| 9 | 0.000879 | -0.107622 | -0.074776 | -0.153810 | -0.067703 |
| 10 | 0.000439 | -0.087584 | -0.071198 | -0.150303 | -0.067698 |

| Box | §215 [exp(L), exp(U)] / boxes / rounds / s | §285 [exp(L), exp(U)] / boxes / rounds / s |
|---|---|---|
| k=1 | [0.9403, 0.9450] / 516 / 13 / 56.7s (certified) | [0.9406, 0.9452] / 106 / 10 / 13.3s (certified) |
| k=2 | [0.9825, 0.9874] / 634 / 12 / 58.5s (certified) | [0.9826, 0.9874] / 111 / 9 / 11.3s (certified) |
| k=4 | [0.9943, 0.9992] / 258 / 10 / 22.6s (certified) | [0.9957, 0.9992] / 64 / 7 / 6.5s (certified) |
| k=6 | [0.9950, 0.9999] / 64 / 7 / 6.8s (certified) | [0.9964, 1.0000] / 16 / 5 / 3.6s (certified) |
| [1,2] | FAIL (element budget >10⁶ at 104.0s) | [0.9822, 0.9871] / 582 / 11 / 50.0s (certified) |

§215 certified 4/5 boxes (failing on `[1, 2]` at `weighted_information`'s internal 10⁶ element budget), whereas §285 certified 5/5 boxes with 4.0×–5.7× fewer boxes and 1.9×–5.2× lower wall time. Over k = 6…10 the fitted log-gap vs log-R slope is 1.055 for centre-optimal Z (confirming fixed-Z O(R) loss) and 0.193 for Z = w (O(1) offset). The O(R) loss does not block certification on these 1D A boxes at eps = 0.005, though it leaves substantial room for §289's tangent dual on tighter tolerances or higher dimensions.
