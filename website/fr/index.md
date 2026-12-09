# TorchOED (français)

[English](../index.md) · [简体中文](../zh/index.md) · **Français** · [Deutsch](../de/index.md)

![TorchOED](../assets/torchoed-banner.png)

**Plans d’expériences optimaux certifiés à grande échelle.**

TorchOED est un cadre de calcul scientifique libre fondé sur PyTorch, réunissant la planification optimale des expériences, l’optimisation mathématique et le calcul GPU. Son API tensorielle unifie les plans classiques et industriels, les expériences guidées par un modèle, l’optimisation robuste et le gain d’information bayésien.

!!! info "État du projet"
    Préversion TestPyPI **0.10.0** · Python ≥ 3.11 · PyTorch ≥ 2.2. Résultats scientifiques de la branche `main`.

## 🔬 Résultats scientifiques

| **10,000,000** | **32.35×** | **99.9999%** | **162** |
|:---:|:---:|:---:|:---:|
| Points candidats résolus | Accélération A100¹ | Objectif d’efficacité¹² | Problèmes de référence |

Résultats de la branche de développement main · 8 décembre 2026.

## ⚡ cuOED · Optimisation accélérée sur GPU

![GPU speedup](../assets/gpu-speedup.svg)

À un million de candidats, le temps médian A-optimal pairwise est de **5,23 s sur A100** et **168,63 s sur CPU**. Les mises à jour de sensibilité de faible rang D/A/I ramènent le coût dominant de O(mp²) à O(mp + p²), avec recalcul périodique de Cholesky et évaluation d’efficacité en float64. Le moteur GPU utilise les primitives CUDA de PyTorch.

¹ A-optimal pairwise, un million de candidats, p = 10, float64 : médiane des rapports appariés sur cinq graines, A100-SXM4-40GB et Xeon à 12 threads sur le même hôte. ² D/A, pairwise/away-step : 120/120 essais de 10⁴ à 10⁶ candidats et 12/12 essais CUDA à 10⁷ sur plusieurs sessions L4 et T4. Borne d’efficacité cible ≥ 1 − 10⁻⁶.

## 🌐 Écosystème scientifique

![TorchOED research ecosystem](../assets/research-ecosystem.svg)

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

## 📊 Résultats reproductibles

[Courbes A100](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu/summary.md) · [Essai L4 à dix millions](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run2/summary.md) · [T4 essai 3](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run3/summary.md) · [T4 essai 4](https://github.com/JohnnyZPiggy/TorchOED/blob/main/reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Rapport technique](https://github.com/JohnnyZPiggy/TorchOED/blob/main/docs/TECH_REPORT.md)

## 📦 Installation

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.10.0
```

Ou depuis le code source :

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## 🚀 Choisir un plan D-optimal

Sélectionnons sept essais sur une grille de deux facteurs à trois niveaux pour un modèle quadratique complet :

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

`ids` contient les indices des lignes de F sélectionnées ; pour le critère D, `objective` est le log-déterminant. `efficiency_lower_bound` est une borne inférieure démontrée : le plan est au moins aussi efficace. Recréez le générateur avec la même graine pour reproduire le résultat.

## 📚 Pour aller plus loin

La documentation détaillée est actuellement en anglais :

- [Critères d’optimalité](../criteria.md)
- [Augmentation des plans et contraintes](../augmentation.md)
- [Modèles PyTorch et expériences séquentielles](../closed_loop.md)
- [Plans d’expériences industriels](../industrial.md)
- [Remplissage de l’espace](../space_filling.md)
- [Comparaison avec PyDOE](../pydoe.md)
- [Performances et validation](../benchmarks.md)
- [Référence API](../api.md)

[Présentation complète du projet en français sur GitHub](https://github.com/JohnnyZPiggy/TorchOED/blob/main/README.fr.md).

## 🖥️ TorchOED Studio

[Démo de relecture (E1 ChemReact, E2 Oats)](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**Exécuter Studio localement** depuis une copie du dépôt :

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

Puis ouvrez <http://127.0.0.1:8000>. Studio tourne entièrement sur votre machine et appelle l’API publique de `torchoed`.
