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

| **10,000,000** | **32.35×** | **99.9999%** | **162** | **146** |
|:---:|:---:|:---:|:---:|:---:|
| Gelöste Kandidatenpunkte | A100-Beschleunigung¹ | Effizienzziel¹² | Benchmark-Probleme | Öffentliche API-Funktionen |

Forschungsergebnisse des Entwicklungszweigs main · 25. Dezember 2026.

## ⚡ cuOED · GPU-beschleunigte Optimierung

![GPU speedup](website/assets/gpu-speedup.svg)

Bei einer Million Kandidaten beträgt die mediane A-optimal-Pairwise-Lösungszeit **5,23 s auf A100** und **168,63 s auf der CPU**. Rangarme D/A/I-Sensitivitätsupdates reduzieren den dominanten Aufwand von O(mp²) auf O(mp + p²), mit periodischer Cholesky-Aktualisierung und Effizienzauswertung in float64. Die GPU-Engine verwendet PyTorch-CUDA-Primitive.

<sub>¹ Klassischer A-optimal-Pairwise-Löser, 10⁶ Kandidaten, p = 10, float64, Median aus 5 gepaarten Verhältnissen auf A100-SXM4-40GB / 12-Thread-Xeon, 2026-12-07 ([Bericht](reports/p5-approx-curves-gpu/summary.md)). ² Klassisch D/A, pairwise/away-step: 120/120 Läufe bei 10⁴–10⁶ und 12/12 CUDA-Läufe bei 10⁷ auf L4/T4 ([run 2](reports/p5-approx-curves-gpu-run2/summary.md), [run 3](reports/p5-approx-curves-gpu-run3/summary.md), [run 4](reports/p5-approx-curves-gpu-run4/summary.md)). Ziel ≥ 1 − 10⁻⁶; standardisierte Maximin-Zertifikate separat.</sub>

## 🧭 Forschungsschwerpunkte

- **Optimierungstheorie:** zertifizierte exakte/approximative DOE, kontinuierliche Schranken, robustes Maximin und Mehrziel-Fronten.
- **GPU-Computing:** cuOED PyTorch-CUDA-Löser, rangarme Updates und Skalierung auf 10⁶–10⁷ Kandidaten.
- **KI & Datenauswahl:** zertifizierte Log-Det-Auswahl, differenzierbare/entscheidungsorientierte Schichten und Fehlerregime-Diagnostik.
- **Kausales & bayessches OED:** Interventions-/Effektallokation unter Konfundierung, analytisches/variationelles EIG, Quanten und inverse Probleme.

## 📄 Hauptpublikation und archivierte Berichte

Ein einziges Hauptmanuskript ist in Vorbereitung: **L18 — TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design** ([`paper/`](paper/)). Frühere Einzelentwürfe sind unverändert als interne technische Berichte in [`report/`](report/) archiviert; siehe [Paper-Pipeline-Register](docs/PAPER_PIPELINE.md) (keine Entwurfsbehauptungen als gesichert dargestellt; Einreichung und Preprints bleiben Scientist-Entscheidungen):

- [L11](report/L11/) — *When Loose Information Surrogates Mislead: Skewed-Prior Regret Maps and Two-Stage Causal Graph Discrimination* (archivierter technischer Bericht)
- [L07](report/L07/) — *Certified Finite-Scenario Standardized Maximin Optimal Design at Scale via Active-Set Screening and Outward Floating-Point Envelopes* (archivierter technischer Bericht)
- [L14](report/L14/) — *Why Information-Optimal Subset Selection Loses to Random Sampling: Outlier Amplification, Label Shift, and Failure of Quota Repairs* (archivierter technischer Bericht)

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
| 🔁 **Differenzierbares und entscheidungsorientiertes OED** | D/A/I-Designschichten mit impliziter Differentiation und entropische Schichten; zertifizierter EVSI und robuster EVSI über TV-, KL- und Wasserstein-Kugeln. |
| 🎚️ **Mehrzieliges OED** | Zertifizierte D–A-, D–E-, Kosten–Informations- und robuste Pareto-Fronten mit Schranken für ganzzahliges Runden; Kompromissfront in Studio. |
| 📚 **Auswahl von Trainingsdaten** | Zertifizierte Log-Det-Auswahl mit Token-Budgets, Gruppenquoten und Lazy- oder stochastischem Greedy, skalierbar bis 10⁶ Zeilen. |
| 🧬 **Kausales OED** | Interventions-, Graph- und Effektallokation für linear-gaußsche SCMs, verdeckte Störgrößen und a-posteriori-robuste Zweistufenpläne. |
| ⚛️ **Quanten-OED** | Fisher-Information der Tomographie, rauschrobuste Messallokation und Allokation bei endlicher Schusszahl. |
| 🧪 **Inverse Probleme und Experimente** | Sensorplatzierung, Abtastzeiten, Eingangsdesign und Populations-PK/PD; A/B-Power, CUPED, Randomisierung und sequentielle Tests. |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [🧬 Kausal](https://johnnyzpiggy.github.io/TorchOED/causal/) · [⚛️ Quanten](https://johnnyzpiggy.github.io/TorchOED/quantum/) · [🎚️ Mehrzielig](https://johnnyzpiggy.github.io/TorchOED/multi_objective/)

## 🆕 Neueste Fortschritte · Dezember 2026

Das Forschungsprogramm der Phase S läuft seit dem 16. Dezember 2026: zertifizierte Pläne mit einer Million Kandidaten, a-posteriori-robuste kausale Pläne und Regret-Karten für Surrogate.

- **Zertifiziertes Maximin mit 10⁶ Kandidaten:** Der Lazy-Zertifikatsscan (§306) zertifiziert den D-optimalen Maximin-Plan S1-M2 auf der CPU 1,52× ([CHANGELOG](CHANGELOG.md), PR #2152) und auf einer Tesla T4 1,362× schneller (A: 1,069×; [Bericht](reports/s1-lazy-cuda/summary.md), PR #2153); Warmstarts der lokalen Teilprobleme senken die A-optimale CPU-Zeit um 23,1 % ([CHANGELOG](CHANGELOG.md), PR #2159).
- **A-Optimalität mit 10⁶ Kandidaten auf einer Tesla T4:** Der Away-Step-Löser zertifiziert Effizienz 0,999999999 in 81,6 s mit 504 MiB GPU-Speicher ([Bericht](reports/p5-cuda-a-1e6/summary.md)).
- **Kausales OED (CPU, 1 Thread):** Der dreistufige Effekt-Workflow ist über 1 000 Wiederholungen für alle 12 Fall-Strategie-Paare kalibriert, und die adaptive Allokation senkt die Posterior-Varianz in jedem Fall ([Bericht](reports/p16-effect-workflow/summary.md)).
- **Zertifizierter Regret in kleiner Dimension (CPU, 2026-12-25):** über 600 eingefrorene K = 3 Zellen erreicht das kombinierte zertifizierte Verhältnis min ρ/r̂ 0,546528 und Median 0,995784 ([Bericht](reports/s-rq2-small-n-cert6/summary.md), PR #2362).
- **0.11.0-Kandidat auf `main`:** Phasen P5–P17 konsolidiert, [146 öffentliche Funktionen](tests/api_signatures.json), keine Entfernungen ([CHANGELOG](CHANGELOG.md); kein offizielles PyPI-Release).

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

[A100-Kurven](reports/p5-approx-curves-gpu/summary.md) · [L4-Zehn-Millionen-Test](reports/p5-approx-curves-gpu-run2/summary.md) · [T4 Lauf 3](reports/p5-approx-curves-gpu-run3/summary.md) · [T4 Lauf 4](reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Technischer Bericht](docs/TECH_REPORT.md) · [S1-Lazy-Scan](reports/s1-lazy-cuda/summary.md) · [T4 A-optimal 10⁶](reports/p5-cuda-a-1e6/summary.md) · [Kausaler Workflow](reports/p16-effect-workflow/summary.md)

## 🤖 Wissenschaftlicher Entwicklungsprozess

Ein von einem Forscher geleitetes KI-Agententeam entwickelt TorchOED mit mathematischen Herleitungen, unabhängiger Prüfung, Implementierung, exakten Referenzlösungen und reproduzierbaren Benchmarks.

## 🧭 Projektstatus

TestPyPI-Vorabversion: **0.10.0**. `main` trägt den **0.11.0-Kandidaten** (kein offizielles PyPI-Release), der P5–P17 zusammenführt; Phase S läuft seit dem 16. Dezember 2026. Siehe [Roadmap](docs/ROADMAP.md), [Funktionsmatrix](docs/CAPABILITY_MATRIX.md) und [Paper-Pipeline](docs/PAPER_PIPELINE.md).

## 📄 Lizenz

[MIT](LICENSE)
