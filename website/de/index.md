# TorchOED (Deutsch)

[English](../index.md) · [简体中文](../zh/index.md) · [Français](../fr/index.md) · **Deutsch**

![TorchOED](../assets/torchoed-banner.png)

**Zertifizierte optimale Versuchsplanung im grossen Massstab.**

TorchOED ist ein quelloffenes PyTorch-natives Framework für wissenschaftliches Rechnen, optimale Versuchsplanung, mathematische Optimierung und GPU-Computing. Eine einheitliche Tensor-API verbindet klassische und industrielle Versuchsplanung mit modellgestützten Experimenten, robuster Optimierung und bayesschem Informationsgewinn.

!!! info "Projektstatus"
    TestPyPI-Vorabversion **0.10.0** · Python ≥ 3.11 · PyTorch ≥ 2.2. Die Forschungsergebnisse beziehen sich auf `main`.

## 🔬 Forschungsergebnisse

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| Gelöste Kandidatenpunkte | A100-Beschleunigung¹ | Effizienzziel¹² | Benchmark-Probleme |

Forschungsergebnisse des Entwicklungszweigs main · 8. Dezember 2026.

## ⚡ cuOED · GPU-beschleunigte Optimierung

![GPU speedup](../assets/gpu-speedup.svg)

Bei einer Million Kandidaten beträgt die mediane A-optimal-Pairwise-Lösungszeit **5,23 s auf A100** und **168,63 s auf der CPU**. Rangarme D/A/I-Sensitivitätsupdates reduzieren den dominanten Aufwand von O(mp²) auf O(mp + p²), mit periodischer Cholesky-Aktualisierung und Effizienzauswertung in float64. Die GPU-Engine verwendet PyTorch-CUDA-Primitive.

¹ A-optimal pairwise, eine Million Kandidaten, p = 10, float64: Median der gepaarten CPU/GPU-Zeitverhältnisse über fünf Startwerte auf demselben A100-SXM4-40GB-/12-Thread-Xeon-Host. ² D/A, pairwise/away-step: 120/120 Läufe bei 10⁴–10⁶ Kandidaten und 12/12 CUDA-Läufe bei 10⁷ über mehrere L4- und T4-Sitzungen. Ziel der Effizienzuntergrenze ≥ 1 − 10⁻⁶.

## 🌐 Forschungsökosystem

![TorchOED research ecosystem](../assets/research-ecosystem.svg)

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

## 📊 Reproduzierbare Ergebnisse

[A100-Kurven](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md) · [L4-Zehn-Millionen-Test](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md) · [T4 Lauf 3](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md) · [T4 Lauf 4](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Technischer Bericht](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/TECH_REPORT.md)

## 📦 Installation

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0
```

Oder aus dem Quellcode:

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## 🚀 Einen D-optimalen Versuchsplan wählen

Für ein vollständiges quadratisches Modell werden sieben Versuche aus einem Gitter mit zwei Faktoren und je drei Stufen ausgewählt:

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

`ids` enthält die Indizes der ausgewählten Zeilen von F; beim D-Kriterium ist `objective` die Log-Determinante. `efficiency_lower_bound` ist eine bewiesene untere Schranke: Der Plan ist mindestens so effizient. Mit demselben Startwert des Zufallsgenerators reproduzieren Sie das Ergebnis.

## 📚 Weiterführende Dokumentation

Die ausführliche Dokumentation ist derzeit auf Englisch verfügbar:

- [Optimalitätskriterien](../criteria.md)
- [Planergänzung und Nebenbedingungen](../augmentation.md)
- [PyTorch-Modelle und sequenzielle Versuche](../closed_loop.md)
- [🏭 Industrielle Versuchsplanung](../industrial.md)
- [Raumfüllende Versuchspläne](../space_filling.md)
- [Vergleich mit PyDOE](../pydoe.md)
- [Leistungsvergleich und Validierung](../benchmarks.md)
- [API-Referenz](../api.md)

[Vollständige Projektübersicht auf Deutsch auf GitHub](https://github.com/JohnnyZPiggy/TorchOED/blob/main/README.de.md).

## 🖥️ TorchOED Studio

[Replay-Demo (E1 ChemReact, E2 Oats)](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**Studio lokal ausführen** (in einer lokalen Kopie des Repositorys):

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

Öffnen Sie dann <http://127.0.0.1:8000>. Studio läuft vollständig auf Ihrem Rechner und nutzt die öffentliche `torchoed`-API.
