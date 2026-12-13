# §246 Q3 — mixed-precision Gram and certificate measurement

AMD Ryzen 7 4800H, Windows CPU. Stacked library baseline: #1710 head `905104ff103acc12714457733b4508ca7445d512` and main `14a946afcf7262865283fdb55a00aa0dc5e96aad`. Run `python reports/p11-mixed-precision/run.py` from the repository root with TorchOED importable. Timings cover only Gram construction and are single-call observations. Seed 246, ten columns, uniform weights for the nine Gram rows.

Python 3.14.6; torch 2.15.0+cpu; CPU, one torch thread.

| m | Chunk | c | eta bound | True eta | Float32 assembly (s) | Float64 Gram (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 256 | 1.5497327e-05 | 0.00016551078 | 3.330256e-08 | 0.0020205 | 0.0011547 |
| 10000 | 4096 | 0.0002444089 | 0.0026108741 | 8.4713275e-07 | 0.00067190002 | 0.00047920001 |
| 10000 | 65536 | 0.00059646266 | 0.0063738982 | 9.6107938e-07 | 0.00071399999 | 0.00048750002 |
| 100000 | 256 | 1.5497327e-05 | 0.00015798101 | 4.0240256e-08 | 0.0139184 | 0.0116532 |
| 100000 | 4096 | 0.0002444089 | 0.0024920945 | 1.7306259e-07 | 0.0051011 | 0.0076524 |
| 100000 | 65536 | 0.0039141286 | 0.040057114 | 1.9376325e-06 | 0.0051982 | 0.0080735 |
| 1000000 | 256 | 1.5497328e-05 | 0.00015613799 | 4.2951159e-09 | 0.1435355 | 0.0952922 |
| 1000000 | 4096 | 0.0002444089 | 0.0024630216 | 3.2652081e-08 | 0.0675619 | 0.0852257 |
| 1000000 | 65536 | 0.0039141286 | 0.039589804 | 8.0858751e-07 | 0.0928082 | 0.1127825 |

Certified loss at m = 10⁶, chunk 4096 (uniform weights): 0.00044555085.

At m = 100,000, chunk 4096, D solver used 2633 iterations. Float64 bound 0.999999991290; mixed precision bound 0.995614801863; loss 0.0043851894.
