<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — Plans d’expériences optimaux avec PyTorch" width="760">

**Plans d’expériences optimaux certifiés à grande échelle.**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.10.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · **Français** · [Deutsch](README.de.md)

[📚 Guide de démarrage en français](https://johnnyzpiggy.github.io/TorchOED/fr/) ·
[🏭 Guide industriel](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[🐍 Migration depuis PyDOE](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[🧩 Matrice des fonctionnalités](docs/CAPABILITY_MATRIX.md) ·
[🧭 Feuille de route](docs/VISION.md)

</div>

TorchOED est un cadre de calcul scientifique libre fondé sur PyTorch, réunissant la planification optimale des expériences, l’optimisation mathématique et le calcul GPU. Son API tensorielle unifie les plans classiques et industriels, les expériences guidées par un modèle, l’optimisation robuste et le gain d’information bayésien.

## 🔬 Résultats scientifiques

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| Points candidats résolus | Accélération A100¹ | Objectif d’efficacité¹² | Problèmes de référence |

Résultats de la branche de développement main · 8 décembre 2026.

## ⚡ cuOED · Optimisation accélérée sur GPU

![GPU speedup](website/assets/gpu-speedup.svg)

À un million de candidats, le temps médian A-optimal pairwise est de **5,23 s sur A100** et **168,63 s sur CPU**. Les mises à jour de sensibilité de faible rang D/A/I ramènent le coût dominant de O(mp²) à O(mp + p²), avec recalcul périodique de Cholesky et évaluation d’efficacité en float64. Le moteur GPU utilise les primitives CUDA de PyTorch.

<sub>¹ A-optimal pairwise, un million de candidats, p = 10, float64 : médiane des rapports appariés sur cinq graines, A100-SXM4-40GB et Xeon à 12 threads sur le même hôte. ² D/A, pairwise/away-step : 120/120 essais de 10⁴ à 10⁶ candidats et 12/12 essais CUDA à 10⁷ sur plusieurs sessions L4 et T4. Borne d’efficacité cible ≥ 1 − 10⁻⁶.</sub>

## 🌐 Écosystème scientifique

![TorchOED research ecosystem](website/assets/research-ecosystem.svg)

| Module | Fonctionnalités |
|---|---|
| 🎯 **TorchOED Core** | Plans exacts, approchés et industriels D/A/I/E, contraintes, blocs, parcelles divisées, mélanges, criblage et expériences séquentielles. |
| ⚡ **cuOED** | Frank–Wolfe pairwise et away-step sur GPU, optimisation multiplicative, mises à jour de faible rang et pas analytiques. |
| 🛡️ **Robust OED** | Maximin standardisé à scénarios finis, bornes de normalisation locale, arrondi et bornes sur les boîtes de paramètres. |
| 🧠 **Bayesian OED** | EIG linéaire-gaussien analytique, sélection gloutonne, NMC, PCE et bornes variationnelles postérieure et marginale. |
| 📐 **Continuous OED** | Enveloppes de sensibilité sur boîtes, boules et simplexes ; 10/10 cas D/I testés sur le simplexe continu atteignent une borne ≥ 0,999999. |
| 🖥️ **TorchOED Studio** | Conception interactive, évaluation, comparaison, exportation, moindres carrés, REML et profilage des prédictions. |
| 📊 **OEDBench** | 162 problèmes : 18 cubes continus, 99 grilles cube/simplexe et 45 grilles dans la boule. R OptimalDesign concorde sur les 144 problèmes finis après les essais initiaux et les reprises à durée prolongée, avec zéro violation de certificat. |
| 🤖 **MCP Server & R Bridge** | Outils MCP sans état et interface R via reticulate ; chacun reproduit les 14 étapes publiées des scénarios Studio. |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/)

## 📦 Installation

```sh
# Pre-release from TestPyPI
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0

# or from source
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

## 🚀 Démarrage rapide

Un plan D-optimal de sept essais pour un modèle quadratique complet à deux facteurs, avec son certificat d’efficacité :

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

Utilisez `criterion="A"` ou `criterion="I"` pour changer de critère, `fixed_ids=` pour compléter un plan déjà réalisé, ou `feasible_candidates` pour restreindre les conditions admissibles.

### 🧪 Blocs et parcelles divisées

```python
import torch
from torchoed import full_factorial, optimal_design, polynomial_features

C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2, include_bias=False)   # blocks absorb the intercept
result = optimal_design(F, 8, blocks=[4, 4],         # two days of four runs
                        generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist())
```

Les plans en parcelles divisées utilisent `whole_plots=`, `hard=` et `eta=`. Le [guide industriel (en anglais)](https://johnnyzpiggy.github.io/TorchOED/industrial/) propose des exemples de plans en parcelles divisées, de mélanges, de criblage et de puissance.

## 📊 Résultats reproductibles

[Courbes A100](reports/p5-approx-curves-gpu/summary.md) · [Essai L4 à dix millions](reports/p5-approx-curves-gpu-run2/summary.md) · [T4 essai 3](reports/p5-approx-curves-gpu-run3/summary.md) · [T4 essai 4](reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Rapport technique](docs/TECH_REPORT.md)

## 🤖 Démarche scientifique

Une équipe d’agents IA dirigée par un chercheur développe TorchOED par dérivation mathématique, vérification indépendante, implémentation, oracles exacts et mesures reproductibles.

## 🧭 État du projet

Préversion TestPyPI : **0.10.0**. Les fonctionnalités et résultats de recherche actuels sont disponibles sur `main`. Voir la [feuille de route](docs/ROADMAP.md) et la [matrice des fonctionnalités](docs/CAPABILITY_MATRIX.md).

## 📄 Licence

[MIT](LICENSE)
