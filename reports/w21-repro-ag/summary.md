# Independent CPU reproduction of W21 approximate-design reports (Refs #711)

- **Base SHA:** `acdcfa2462cc1ad053166b26196c25bec3060b08`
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
            38
```

## Commands executed (`PYTHONPATH=src`, no `--freeze`)

| Command | Exit code | Wall seconds (process) | Wall seconds (script-reported) |
|---|---:|---:|---:|
| `.venv\Scripts\python.exe reports/w21-optimaldesign-refs/run.py` | 0 | 4.634314 | 0.019701 |
| `.venv\Scripts\python.exe reports/w21-optimaldesign-rounding/run.py` | 0 | 0.284298 | 0.076745 |

## Regenerated vs committed PASS/FAIL counts

| Directory | Regenerated counts | Committed counts |
|---|---|---|
| `reports/w21-optimaldesign-refs` | `5 PASS, 0 FAIL` (`summary.md`: `Checks: 5 PASS, 0 FAIL; P1 closed-form: True.`) | `5 PASS / 0 FAIL` |
| `reports/w21-optimaldesign-rounding` | `20 PASS, 0 FAIL, 0 NOT_RUN`; Fraction rule `20 PASS, 0 FAIL` (`run.py` writes `results.json`; `summary.md` prints `20 PASS, 0 FAIL, 0 NOT_RUN` and `Independent Fraction rule: 20 PASS, 0 FAIL`) | `20 PASS / 0 FAIL` and Fraction rule `20 PASS` |

Numeric differences are in diff.txt; the Architect judges them.
