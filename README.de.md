<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — Optimale Versuchsplanung mit PyTorch" width="760">

**Zertifizierte optimale Versuchsplanung im grossen Massstab.**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.10.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Français](README.fr.md) · **Deutsch**

[📚 Schnelleinstieg auf Deutsch](https://johnnyzpiggy.github.io/TorchOED/de/) ·
[🏭 Industrielle Versuchsplanung](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[🐍 Umstieg von PyDOE](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[🧩 Funktionsmatrix](docs/CAPABILITY_MATRIX.md) ·
[🧭 Roadmap](docs/VISION.md)

</div>

TorchOED ist ein quelloffenes PyTorch-natives Framework für wissenschaftliches Rechnen, optimale Versuchsplanung, mathematische Optimierung und GPU-Computing. Eine einheitliche Tensor-API verbindet klassische und industrielle Versuchsplanung mit modellgestützten Experimenten, robuster Optimierung und bayesschem Informationsgewinn.

## 🔬 Forschungsergebnisse

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| Gelöste Kandidatenpunkte | A100-Beschleunigung¹ | Effizienzziel¹² | Benchmark-Probleme |

Forschungsergebnisse des Entwicklungszweigs main · 8. Dezember 2026.

## ⚡ cuOED · GPU-beschleunigte Optimierung

![GPU speedup](website/assets/gpu-speedup.svg)

Bei einer Million Kandidaten beträgt die mediane A-optimal-Pairwise-Lösungszeit **5,23 s auf A100** und **168,63 s auf der CPU**. Rangarme D/A/I-Sensitivitätsupdates reduzieren den dominanten Aufwand von O(mp²) auf O(mp + p²), mit periodischer Cholesky-Aktualisierung und Effizienzauswertung in float64. Die GPU-Engine verwendet PyTorch-CUDA-Primitive.

<sub>¹ A-optimal pairwise, eine Million Kandidaten, p = 10, float64: Median der gepaarten CPU/GPU-Zeitverhältnisse über fünf Startwerte auf demselben A100-SXM4-40GB-/12-Thread-Xeon-Host. ² D/A, pairwise/away-step: 120/120 Läufe bei 10⁴–10⁶ Kandidaten und 12/12 CUDA-Läufe bei 10⁷ über mehrere L4- und T4-Sitzungen. Ziel der Effizienzuntergrenze ≥ 1 − 10⁻⁶.</sub>

## 🌐 Forschungsökosystem

![TorchOED research ecosystem](website/assets/research-ecosystem.svg)

| Module | Kernfunktionen |
|---|---|
| 🎯 **TorchOED Core** | Exakte, approximative und industrielle D/A/I/E-Versuchsplanung, Nebenbedingungen, Blöcke, Split-Plots, Mischungen, Screening und sequenzielle Experimente. |
| ⚡ **cuOED** | GPU-Pairwise- und Away-step-Frank–Wolfe, multiplikative Optimierung, rangarme Updates und analytische Schrittweiten. |
| 🛡️ **Robust OED** | Standardisiertes Maximin bei endlichen Szenarien, lokale Normierungsschranken, Rundung und Parameterbox-Schranken. |
| 🧠 **Bayesian OED** | Analytischer linear-gaussscher EIG, Greedy-Auswahl, NMC, PCE sowie variationelle Posterior- und Marginalschranken. |
| 📐 **Continuous OED** | Gitterfreie Sensitivitätsschranken auf Boxen, Kugeln und Simplizes; 10/10 getestete kontinuierliche D/I-Simplex-Fälle erreichen ≥ 0,999999. |
| 🖥️ **TorchOED Studio** | Interaktive Planung, Bewertung, Vergleich, Export, kleinste Quadrate, REML und Vorhersageprofil. |
| 📊 **OEDBench** | 162 Benchmark-Probleme: 18 kontinuierliche Würfel, 99 endliche Würfel-/Simplex-Gitter und 45 Kugelgitter. R OptimalDesign stimmt bei allen 144 endlichen Problemen nach Erstläufen und verlängerten Wiederholungsläufen überein, bei null Zertifikatsverletzungen. |
| 🤖 **MCP Server & R Bridge** | Zustandslose MCP-Werkzeuge und R-Schnittstelle via reticulate; beide reproduzieren 14 veröffentlichte Studio-Ablaufschritte. |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/)

## 📦 Installation

```sh
# Pre-release from TestPyPI
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0

# or from source
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

## 🚀 Schnelleinstieg

Ein D-optimaler Plan mit sieben Versuchsläufen für ein vollständiges quadratisches Modell mit zwei Faktoren, einschliesslich Effizienzzertifikat:

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design

C = full_factorial((3, 3)).double() - 1          # 3×3 grid of candidate settings
F = polynomial_features(C, 2)                     # full quadratic model
result = optimal_design(F, 7, criterion="D",
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())                     # chosen candidate rows
print(result["efficiency_lower_bound"])           # proved lower bound on D-efficiency
```

Mit `criterion="A"` oder `criterion="I"` wählen Sie andere Kriterien. Mit `fixed_ids=` ergänzen Sie bereits durchgeführte Versuche; `feasible_candidates` beschränkt die Kandidaten auf zulässige Bedingungen.

### 🧪 Block- und Spaltanlagenversuche

```python
import torch
from torchoed import full_factorial, optimal_design, polynomial_features

C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2, include_bias=False)   # blocks absorb the intercept
result = optimal_design(F, 8, blocks=[4, 4],         # two days of four runs
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())
```

Für Spaltanlagenversuche stehen `whole_plots=`, `hard=` und `eta=` zur Verfügung. Der [Leitfaden zur industriellen Versuchsplanung (Englisch)](https://johnnyzpiggy.github.io/TorchOED/industrial/) enthält Beispiele zu Split-Plot, Mischungen, Screening und Teststärke.

## 📊 Reproduzierbare Ergebnisse

[A100-Kurven](reports/p5-approx-curves-gpu/summary.md) · [L4-Zehn-Millionen-Test](reports/p5-approx-curves-gpu-run2/summary.md) · [T4 Lauf 3](reports/p5-approx-curves-gpu-run3/summary.md) · [T4 Lauf 4](reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Technischer Bericht](docs/TECH_REPORT.md)

## 🤖 Wissenschaftlicher Entwicklungsprozess

Ein von einem Forscher geleitetes KI-Agententeam entwickelt TorchOED mit mathematischen Herleitungen, unabhängiger Prüfung, Implementierung, exakten Referenzlösungen und reproduzierbaren Benchmarks.

## 🧭 Projektstatus

TestPyPI-Vorabversion: **0.10.0**. Aktuelle Entwicklungsfunktionen und Forschungsergebnisse stehen auf `main` bereit. Siehe [🧭 Roadmap](docs/ROADMAP.md) und [🧩 Funktionsmatrix](docs/CAPABILITY_MATRIX.md).

## 📄 Lizenz

[MIT](LICENSE)
