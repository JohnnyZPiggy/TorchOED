# P12 Matrix-Free CG Adjoint Cost Report (§251)

Command: `.venv\Scripts\python.exe reports/p12-cg-adjoint/run.py`

## Environment
- CPU: AMD Ryzen 7 4800H with Radeon Graphics
- Threads: 8 (logical CPUs: 16)
- OS: Windows-11-10.0.26300-SP0
- Python: 3.14.6
- PyTorch: 2.15.0+cpu
- `main` SHA: `bfd5bf64597e6cecfd411ce8f832424106caced8`
- Parameters: `tau = 0.1`, `adjoint_tol = 1e-8`, seeded `torch.randn(m, p, dtype=torch.float64)` (seed `251 + m + p`)

## Results

| m | p | fwd wb (s) | bwd wb (s) | RSS wb (MB) | fwd cg (s) | bwd cg (s) | RSS cg (MB) | CG iters | final E_grad | \|\|g_cg - g_wb\|\|_F |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 10 | 0.062 | 0.014 | 23.1 | 0.064 | 0.143 | 22.6 | 75 | 2.09e-09 | 2.26e-14 |
| 10000 | 20 | 0.298 | 0.037 | 64.8 | 0.342 | 0.592 | 64.3 | 145 | 2.54e-09 | 8.30e-15 |
| 10000 | 30 | 1.194 | 0.119 | 137.8 | 1.479 | 1.227 | 132.2 | 180 | 7.30e-09 | 9.09e-15 |
| 100000 | 10 | 1.213 | 0.123 | 206.8 | 1.130 | 2.216 | 228.8 | 80 | 3.77e-10 | 3.92e-14 |
| 100000 | 20 | 3.552 | 0.396 | 578.4 | 3.172 | 10.350 | 610.4 | 155 | 2.80e-09 | 1.48e-14 |
| 100000 | 30 | 12.287 | 1.102 | 1174.3 | 12.671 | 20.189 | 1172.6 | 190 | 4.82e-09 | 1.20e-14 |

## Facts
- All six `(m, p)` rows completed within the 3 min per-row cap and met `E_grad <= 1e-8`; true gradient differences `||g_cg - g_wb||_F` ranged from `8.30e-15` to `3.92e-14`.
- On this CPU for `p <= 30`, `adjoint="cg"` backward took 10.0x to 26.1x longer than `adjoint="woodbury"` (e.g., 20.189 s vs 1.102 s at `m = 100000, p = 30`).
- Because the forward Newton pass still uses Woodbury, total process peak RSS increase is similar for both modes (`1172.6 MB` vs `1174.3 MB` at `m = 100000, p = 30`).
