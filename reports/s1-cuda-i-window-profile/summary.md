# Pre-registered Predictions — S1-M2 CUDA maximin I windowed profile (#2357)

- **P1:** `_maximin_ratio_certified_i` is called ≥ 5 times per solve.
- **P2:** in the active window, device-to-host sync ops account for ≥ 20 % of self CPU time.
- **P3:** the wrapped functions of (a) explain ≥ 80 % of the time outside `_maximin_locals`.
