# Independent CPU reproduction of W21 approximate-design reports after solve change (Refs #715)

- **Base SHA:** `98f3f3a7699448d610614d53e050f47a4e1567c2` (includes #709 merged as `6222fd8` via PR #718)
- **CPU model:** AMD Ryzen 7 4800H (`env.json` `cpu`: `AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD`, `cpu_count`: `16`)
- **Python:** `3.14.6 | packaged by Anaconda, Inc. | (main, Jul  9 2026, 14:29:05) [MSC v.1942 64 bit (AMD64)]`
- **torch:** `2.15.0+cpu`
- **Thread count (`env.json`):** `8`
- **Seeds:** neither script draws random numbers (`reports/w21-optimaldesign-refs/run.py` and `reports/w21-optimaldesign-rounding/run.py` are deterministic; the frozen `r.json` input in `reports/w21-optimaldesign-rounding/` records R seed `20261129`).

## Machine load at start

Command: `Get-CimInstance Win32_Processor | Select-Object LoadPercentage`

```text
LoadPercentage
--------------
            48
```

## Comparison with evidence 1/3 (#711, same machine and venv only)

Commands executed with `PYTHONPATH=src`, no `--freeze`:

| Command | Exit code (this run) | Exit code (#711) | Process wall s (this run) | Process wall s (#711) | Script wall s (this run) | Script wall s (#711) | PASS/FAIL counts (this run) | PASS/FAIL counts (#711) | Committed counts |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `.venv\Scripts\python.exe reports/w21-optimaldesign-refs/run.py` | 0 | 0 | 4.204678 | 4.634314 | 0.034722 | 0.019701 | `5 PASS, 0 FAIL` (`summary.md`: `Checks: 5 PASS, 0 FAIL; P1 closed-form: True.`) | `5 PASS, 0 FAIL` | `5 PASS / 0 FAIL` |
| `.venv\Scripts\python.exe reports/w21-optimaldesign-rounding/run.py` | 0 | 0 | 0.232909 | 0.284298 | 0.080234 | 0.076745 | `20 PASS, 0 FAIL, 0 NOT_RUN`; Fraction rule `20 PASS, 0 FAIL` | `20 PASS, 0 FAIL, 0 NOT_RUN`; Fraction rule `20 PASS, 0 FAIL` | `20 PASS / 0 FAIL` and Fraction rule `20 PASS` |

Numeric differences are in diff.txt; the Architect judges them.
