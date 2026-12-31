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

| **10,000,000** | **32.35×** | **99.9999%** | **162** | **146** |
|:---:|:---:|:---:|:---:|:---:|
| Points candidats résolus | Accélération A100¹ | Objectif d’efficacité¹² | Problèmes de référence | Fonctions d’API publiques |

Résultats de la branche de développement main · 25 décembre 2026.

## ⚡ cuOED · Optimisation accélérée sur GPU

![GPU speedup](website/assets/gpu-speedup.svg)

À un million de candidats, le temps médian A-optimal pairwise est de **5,23 s sur A100** et **168,63 s sur CPU**. Les mises à jour de sensibilité de faible rang D/A/I ramènent le coût dominant de O(mp²) à O(mp + p²), avec recalcul périodique de Cholesky et évaluation d’efficacité en float64. Le moteur GPU utilise les primitives CUDA de PyTorch.

<sub>¹ Solveur classique A-optimal pairwise, 10⁶ candidats, p = 10, float64, médiane de 5 rapports appariés sur A100-SXM4-40GB / Xeon 12 threads, 2026-12-07 ([rapport](reports/p5-approx-curves-gpu/summary.md)). ² D/A classique, pairwise/away-step : 120/120 essais à 10⁴–10⁶ et 12/12 essais CUDA à 10⁷ sur L4/T4 ([run 2](reports/p5-approx-curves-gpu-run2/summary.md), [run 3](reports/p5-approx-curves-gpu-run3/summary.md), [run 4](reports/p5-approx-curves-gpu-run4/summary.md)). Objectif ≥ 1 − 10⁻⁶ ; certificats maximin standardisés suivis séparément.</sub>

## 🧭 Axes de recherche

- **Théorie de l’optimisation :** plans exacts/approchés certifiés, enveloppes continues, maximin robuste et fronts multi-objectifs.
- **Calcul GPU :** solveurs cuOED PyTorch CUDA, mises à jour de faible rang et passage à 10⁶–10⁷ candidats.
- **IA et sélection de données :** sélection log-det certifiée, couches différentiables/orientées décision et diagnostics d’échec.
- **OED causale et bayésienne :** allocation d’interventions/effets sous confusion, EIG analytique/variationnel, quantique et problèmes inverses.

## 📄 Article principal et rapports archivés

Un seul manuscrit principal est en préparation : **L18 — TorchOED: a PyTorch-native framework for certified, scalable and differentiable optimal experimental design** ([`paper/`](paper/)). Les anciens brouillons indépendants sont archivés sans modification comme rapports techniques internes dans [`report/`](report/) ; voir le [registre des manuscrits](docs/PAPER_PIPELINE.md) (aucune affirmation provisoire n’est présentée comme établie ; soumission et prépublications restent décidées par le Scientist) :

- [L11](report/L11/) — *When Loose Information Surrogates Mislead: Skewed-Prior Regret Maps and Two-Stage Causal Graph Discrimination* (rapport technique archivé)
- [L07](report/L07/) — *Certified Finite-Scenario Standardized Maximin Optimal Design at Scale via Active-Set Screening and Outward Floating-Point Envelopes* (rapport technique archivé)
- [L14](report/L14/) — *Why Information-Optimal Subset Selection Loses to Random Sampling: Outlier Amplification, Label Shift, and Failure of Quota Repairs* (rapport technique archivé)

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
| 🔁 **OED différentiable et orientée décision** | Couches de plans D/A/I par différentiation implicite et couches entropiques ; EVSI certifiée et EVSI robuste sur boules TV, KL et Wasserstein. |
| 🎚️ **OED multi-objectif** | Fronts de Pareto certifiés D–A, D–E, coût–information et robustes, avec bornes d’arrondi entier ; front de compromis dans Studio. |
| 📚 **Sélection de données d’entraînement** | Sélection log-det certifiée avec budgets de tokens, quotas par groupe et glouton paresseux ou stochastique, jusqu’à 10⁶ lignes. |
| 🧬 **OED causale** | Allocation d’interventions, de graphes et d’effets pour SCM linéaires gaussiens, confusion cachée et plans en deux étapes robustes a posteriori. |
| ⚛️ **OED quantique** | Information de Fisher en tomographie, allocation de mesures robuste au bruit et à nombre de tirs fini. |
| 🧪 **Problèmes inverses et expérimentation** | Placement de capteurs, temps d’échantillonnage, conception d’entrées et PK/PD de population ; puissance A/B, CUPED, randomisation et tests séquentiels. |

[🎮 Studio demo](https://johnnyzpiggy.github.io/TorchOED/studio/?replay) · [📘 API](https://johnnyzpiggy.github.io/TorchOED/api/) · [🔗 R Bridge](https://johnnyzpiggy.github.io/TorchOED/r_bridge/) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [🧬 Causal](https://johnnyzpiggy.github.io/TorchOED/causal/) · [⚛️ Quantique](https://johnnyzpiggy.github.io/TorchOED/quantum/) · [🎚️ Multi-objectif](https://johnnyzpiggy.github.io/TorchOED/multi_objective/)

## 🆕 Dernières avancées · décembre 2026

Le programme de recherche de la phase S a démarré le 16 décembre 2026 : plans certifiés à un million de candidats, plans causaux robustes a posteriori et cartes de regret des substituts.

- **Maximin certifié à 10⁶ candidats :** le balayage paresseux du certificat (§306) certifie le plan maximin D-optimal S1-M2 1,52× plus vite sur CPU ([CHANGELOG](CHANGELOG.md), PR #2152) et 1,362× plus vite sur Tesla T4 (A : 1,069× ; [rapport](reports/s1-lazy-cuda/summary.md), PR #2153) ; le démarrage à chaud des sous-problèmes locaux réduit de 23,1 % le temps CPU en A-optimalité ([CHANGELOG](CHANGELOG.md), PR #2159).
- **A-optimalité à 10⁶ sur Tesla T4 :** le solveur away-step certifie une efficacité de 0,999999999 en 81,6 s avec 504 MiB de mémoire GPU ([rapport](reports/p5-cuda-a-1e6/summary.md)).
- **OED causale (CPU, 1 thread) :** le flux d’estimation d’effet en trois étapes est calibré sur les 12 paires cas–politique pour 1 000 répétitions, et l’allocation adaptative réduit la variance a posteriori dans chaque cas ([rapport](reports/p16-effect-workflow/summary.md)).
- **Regret certifié en petite dimension (CPU, 2026-12-25) :** sur 600 cellules K = 3 gelées, rapport certifié combiné min ρ/r̂ 0,546528 et médiane 0,995784 ([rapport](reports/s-rq2-small-n-cert6/summary.md), PR #2362).
- **Candidate 0.11.0 sur `main` :** phases P5–P17 consolidées, [146 fonctions publiques](tests/api_signatures.json), aucune suppression ([CHANGELOG](CHANGELOG.md) ; pas une version officielle PyPI).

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

[Courbes A100](reports/p5-approx-curves-gpu/summary.md) · [Essai L4 à dix millions](reports/p5-approx-curves-gpu-run2/summary.md) · [T4 essai 3](reports/p5-approx-curves-gpu-run3/summary.md) · [T4 essai 4](reports/p5-approx-curves-gpu-run4/summary.md) · [📊 OEDBench](https://johnnyzpiggy.github.io/TorchOED/oedbench/) · [Rapport technique](docs/TECH_REPORT.md) · [Balayage paresseux S1](reports/s1-lazy-cuda/summary.md) · [A-optimal 10⁶ sur T4](reports/p5-cuda-a-1e6/summary.md) · [Flux causal](reports/p16-effect-workflow/summary.md)

## 🤖 Démarche scientifique

Une équipe d’agents IA dirigée par un chercheur développe TorchOED par dérivation mathématique, vérification indépendante, implémentation, oracles exacts et mesures reproductibles.

## 🧭 État du projet

Préversion TestPyPI : **0.10.0**. `main` porte la **candidate 0.11.0** (pas une version officielle PyPI), qui consolide P5–P17 ; la phase S avance depuis le 16 décembre 2026. Voir la [feuille de route](docs/ROADMAP.md), la [matrice des fonctionnalités](docs/CAPABILITY_MATRIX.md) et le [registre des manuscrits](docs/PAPER_PIPELINE.md).

## 📄 Licence

[MIT](LICENSE)
