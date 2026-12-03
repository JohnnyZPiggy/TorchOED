<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — Optimale Versuchsplanung mit PyTorch" width="760">

**Ein Effizienzzertifikat für jeden optimalen Versuchsplan.**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.10.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [Français](README.fr.md) · **Deutsch**

[Schnelleinstieg auf Deutsch](https://johnnyzpiggy.github.io/TorchOED/de/) ·
[Industrielle Versuchsplanung](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[Umstieg von PyDOE](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[Funktionsmatrix](docs/CAPABILITY_MATRIX.md) ·
[Roadmap](docs/VISION.md)

</div>

TorchOED ist eine quelloffene Bibliothek für optimale Versuchsplanung (Optimal Experimental Design, OED) auf Basis von PyTorch. Sie unterstützt Forschende und Ingenieure bei der Auswahl von Versuchsbedingungen unter einem begrenzten Versuchsbudget, um Modellparameter präziser zu schätzen oder die Vorhersagegenauigkeit zu verbessern. Klassische und industrielle Versuchsplanung sowie modellbasierte Versuchsplanung mit PyTorch werden in einer einheitlichen Tensor-API zusammengeführt.

## Warum TorchOED?

| Vorteil | Beschreibung |
|---|---|
| 🎓 **Zertifizierte Versuchspläne** | Jeder optimale Versuchsplan erhält eine bewiesene untere Schranke seiner Effizienz (Äquivalenzsatz und Dualität): Sie wissen, wie weit er höchstens vom bestmöglichen Plan entfernt ist. Auch extern erzeugte Pläne lassen sich zertifizieren. |
| 🏭 **Industrielle Versuchsplanung in Python** | Block- und Spaltanlagenversuche (Split-Plot) für schwer veränderbare Faktoren, Mischungs- und Mischungs-Prozess-Pläne, Kovariaten, teilfaktorielle Pläne mit Aliasstruktur, Plackett–Burman, zentral zusammengesetzte Pläne, Box–Behnken, definitive Screening-Pläne, raumfüllende Latin-Hypercube-Pläne (Maximin, MaxPro, gleichmässig), flexible Raumfüllung unter Nebenbedingungen, Teststärke und Plandiagnostik. |
| 🔥 **PyTorch-Modelle** | `jacobian_features(model, X)` nutzt automatische Differenzierung, um Jacobi-Merkmale nichtlinearer Modelle oder neuronaler Netze für lokal optimale Versuchspläne zu berechnen; `next_batch` schlägt in einer Ask/Tell-Schleife die nächste Versuchsserie vor. |
| ⚡ **GPU-Beschleunigung** | Die Austauschsuche läuft auf der GPU. In einem D-optimalen Test mit fünf Faktoren und 100 000 Kandidaten benötigte TorchOED rund drei Minuten, während PyDOE das Zeitlimit überschritt. Siehe [Leistungsvergleich](#leistungsvergleich). |

Einzige Laufzeitabhängigkeit: `torch>=2.2`. Python ≥ 3.11. Getestet unter Linux, Windows und macOS.

## Installation

```sh
# Pre-release from TestPyPI
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0

# or from source
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

## Schnelleinstieg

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

### Block- und Spaltanlagenversuche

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

## Funktionsumfang

| Bereich | Funktionen |
|---|---|
| Optimale Versuchspläne | `optimal_design` (D, A, I, kombinierte Kriterien und Alias-Strafterm; Blöcke, Grossparzellen, Kovariaten, Planergänzung), `next_batch` |
| Klassische Versuchspläne | `full_factorial`, `ff2n`, `fractional_factorial`, `fold_over`, `plackett_burman`, `central_composite`, `box_behnken`, `definitive_screening`, `lhs`, `sobol` |
| Mischungsversuche | `simplex_lattice`, `simplex_centroid`, `mixture_vertices`, `scheffe_features`, `mixture_process_features` |
| Modelle und Merkmale | `polynomial_features`, `effects_coding`, `feasible_candidates`, `jacobian_features` |
| Bewertung | `design_diagnostics` (Korrelation, VIF, Vorhersagevarianz, Teststärke), `word_length_pattern`, D/A/E/c/G/V/I Kriterien |

Der aktuelle Stand der Kriterien, Planergänzung, Zertifikate, Diagnostik, GPU-Unterstützung und externen Referenzen ist in der [Funktionsmatrix](docs/CAPABILITY_MATRIX.md) dokumentiert.

## Leistungsvergleich

**Vergleich mit PyDOE 1.6.0**: D-optimale Pläne, vollständiges quadratisches Modell, zufällige Kandidaten, derselbe Colab-Rechner (Tesla T4), Sekunden pro Neustart. [Vollständiger Bericht](reports/w5-crossover/run2-summary.md).

| Faktoren | Kandidaten | PyDOE (schnellster von 3) | TorchOED CPU | TorchOED GPU |
|---|---|---|---|---|
| 3 | 10³ | 4.5 s | **0.7 s** | 1.0 s |
| 5 | 10³ | 7.3 s | **0.8 s** | 1.7 s |
| 5 | 10⁴ | 199 s | 41 s | **9.2 s** |
| 5 | 10⁵ | Zeitlimit (> 30 min) | Zeitlimit | **188 s** |

In vier der fünf Fälle, in denen beide Werkzeuge fertig wurden, erreichte TorchOED eine mindestens ebenso hohe Log-Determinante. Bei drei Faktoren und 100 000 Kandidaten lag der Wert um 0,02 unter PyDOEs `fedorov` (21,75 gegenüber 21,77). Die zertifizierte Effizienzuntergrenze der TorchOED-Pläne in diesen Tests beträgt etwa 0,97.

**Vergleich mit R** (einheitliche Bewertungsmetrik): Übereinstimmung beim teilfaktoriellen Katalog von FrF2 (22/22), bei Plackett–Burman (3/3), bei allen zentral zusammengesetzten und Box–Behnken-Referenzen von rsm sowie beim Split-Plot-Beispiel von skpr. Ein geblockter Wirkungsflächenversuch erzielte ein höheres D-Kriterium als `optBlock` von AlgDesign (Log-Determinante 18,03 gegenüber 16,78). Jeder externe Lauf dokumentiert die genauen R- und Paketversionen. Siehe [Berichte](reports/README.md).

## Entwicklung und Roadmap

TorchOED wird von einem Doktoranden mit einem Team von KI-Agenten entwickelt: Ein Architekt-Agent schreibt die mathematischen Spezifikationen und prüft jeden Pull Request an einem exakten Commit; Engineer-Agenten implementieren, testen und messen. Jeder Merge braucht grüne CI unter Linux, Windows und macOS; jede neue Identität wird gegen exakte rationale oder erschöpfende Orakel geprüft; eingefrorene Hold-out-Fälle laufen einmal pro Woche und werden unverändert berichtet. Der gesamte Prozess ist öffentlich in Issues und Pull Requests.

Das Projekt befindet sich vor Version 1.0 (0.10.0 auf TestPyPI); die API kann sich noch ändern. Die Roadmap umfasst raumfüllende Versuchspläne, Bayes'sche I-/D-optimale Pläne, simulationsbasierte Teststärke für generalisierte lineare Modelle, Auswertung mittels kleinster Quadrate und REML, TorchOED Studio, Bayes'sche und Minimax-Pläne auf der GPU sowie Version 1.0 auf PyPI. Details in der [Roadmap](docs/VISION.md).

[TorchOED Studio – Replay-Demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

## Lizenz

[MIT](LICENSE)
