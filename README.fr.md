<div align="center">

<img src="website/assets/torchoed-banner.png" alt="TorchOED — Plans d’expériences optimaux avec PyTorch" width="760">

**Un certificat d’efficacité pour chaque plan optimal.**

[![CI](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnnyZPiggy/TorchOED/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://johnnyzpiggy.github.io/TorchOED/)
[![TestPyPI](https://img.shields.io/badge/TestPyPI-0.8.0-orange)](https://test.pypi.org/project/torchoed/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · **Français** · [Deutsch](README.de.md)

[Guide de démarrage en français](https://johnnyzpiggy.github.io/TorchOED/fr/) ·
[Guide industriel](https://johnnyzpiggy.github.io/TorchOED/industrial/) ·
[Migration depuis PyDOE](https://johnnyzpiggy.github.io/TorchOED/pydoe/) ·
[Matrice des fonctionnalités](docs/CAPABILITY_MATRIX.md) ·
[Feuille de route](docs/VISION.md)

</div>

TorchOED est une bibliothèque libre de planification optimale des expériences (Optimal Experimental Design, OED) fondée sur PyTorch. Elle aide les chercheurs et les ingénieurs à choisir les conditions expérimentales sous un budget limité, afin de mieux estimer les paramètres d’un modèle ou d’améliorer la précision des prédictions. Elle réunit les plans classiques et industriels ainsi que les plans fondés sur des modèles PyTorch dans une API tensorielle unique.

## Pourquoi TorchOED ?

| Atout | Description |
|---|---|
| 🎓 **Plans certifiés** | Chaque plan optimal est accompagné d’une borne inférieure démontrée de son efficacité, fondée sur la dualité et le théorème d’équivalence. Cette borne quantifie la perte maximale d’efficacité par rapport au meilleur plan possible ; elle ne prouve pas nécessairement l’optimalité globale. Il est également possible de certifier un plan obtenu ailleurs. |
| 🏭 **Plans d’expériences industriels en Python** | Plans en blocs, parcelles divisées (split-plot) pour les facteurs difficiles à modifier, plans de mélanges et mélange–procédé, covariables, plans factoriels fractionnaires avec structure de confusion des effets, Plackett–Burman, composites centrés, Box–Behnken, plans de criblage définitifs, hypercubes latins (maximin, MaxPro, uniformes), remplissage rapide de domaines sous contraintes, puissance statistique et diagnostics. |
| 🔥 **Modèles PyTorch** | `jacobian_features(model, X)` utilise la différentiation automatique pour construire les caractéristiques jacobiennes d’un modèle non linéaire ou d’un réseau de neurones en vue d’un plan localement optimal ; `next_batch` propose le prochain lot d’expériences dans une boucle ask/tell. |
| ⚡ **Calcul à grande échelle sur GPU** | La recherche par échanges s’exécute sur GPU : dans un test D-optimal à cinq facteurs et 100 000 candidats, TorchOED a terminé en environ trois minutes, tandis que PyDOE a dépassé la limite de temps. Voir [Tests de performance](#tests-de-performance). |

Seule dépendance à l’exécution : `torch>=2.2`. Python ≥ 3.11. Testé sous Linux, Windows et macOS.

## Installation

```sh
# Pre-release from TestPyPI
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.8.0

# or from source
git clone https://github.com/JohnnyZPiggy/TorchOED.git
pip install -e TorchOED
```

## Démarrage rapide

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

### Blocs et parcelles divisées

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

## Fonctionnalités

| Domaine | Fonctions |
|---|---|
| Plans optimaux | `optimal_design` (D, A, I, critères composites et pénalisation de la confusion ; blocs, parcelles principales, covariables, augmentation), `next_batch` |
| Plans classiques | `full_factorial`, `ff2n`, `fractional_factorial`, `fold_over`, `plackett_burman`, `central_composite`, `box_behnken`, `definitive_screening`, `lhs`, `sobol` |
| Mélanges | `simplex_lattice`, `simplex_centroid`, `mixture_vertices`, `scheffe_features`, `mixture_process_features` |
| Modèles et caractéristiques | `polynomial_features`, `effects_coding`, `feasible_candidates`, `jacobian_features` |
| Évaluation | `design_diagnostics` (corrélation, VIF, variance de prédiction, puissance), `word_length_pattern`, D/A/E/c/G/V/I critères |

L’état de chaque fonctionnalité — critères, augmentation, certificats, diagnostics, GPU et références externes — est suivi dans la [matrice des fonctionnalités](docs/CAPABILITY_MATRIX.md). Les critères d’évaluation et ceux disponibles dans le solveur ne coïncident pas nécessairement.

## Tests de performance

**Comparaison avec PyDOE 1.6.0** : plans D-optimaux, modèle quadratique complet, candidats aléatoires, même machine Colab (Tesla T4), temps par redémarrage. [Rapport complet](reports/w5-crossover/run2-summary.md).

| Facteurs | Candidats | PyDOE (meilleur de 3) | TorchOED CPU | TorchOED GPU |
|---|---|---|---|---|
| 3 | 10³ | 4.5 s | **0.7 s** | 1.0 s |
| 5 | 10³ | 7.3 s | **0.8 s** | 1.7 s |
| 5 | 10⁴ | 199 s | 41 s | **9.2 s** |
| 5 | 10⁵ | délai dépassé (> 30 min) | délai dépassé | **188 s** |

Lorsque les deux outils ont terminé, TorchOED a obtenu un log-déterminant au moins aussi élevé dans quatre cas sur cinq. À trois facteurs et 100 000 candidats, le résultat était inférieur de 0,02 à celui de `fedorov` de PyDOE (21,75 contre 21,77). Les plans TorchOED de ces essais ont une borne d’efficacité certifiée d’environ 0,97. Ces résultats concernent uniquement les configurations testées.

**Validation croisée avec R** (même métrique) : concordance du catalogue factoriel fractionnaire FrF2 (22/22) et des plans Plackett–Burman (3/3), de toutes les références composites centrées et Box–Behnken de rsm, ainsi que de l’exemple split-plot de skpr. Un cas de surface de réponse en blocs obtient un critère D supérieur à celui de `optBlock` d’AlgDesign (log-déterminant 18,03 contre 16,78). Les versions exactes de R et des paquets sont consignées, ainsi que les références non exécutées. Voir les [rapports](reports/README.md).

## Développement et feuille de route

TorchOED est développé par un doctorant avec une équipe d’agents IA. Les spécifications mathématiques, les revues indépendantes, les implémentations et les mesures sont documentées publiquement dans les Issues et Pull Requests. Le projet s’appuie sur une intégration continue multiplateforme, des références exactes ou exhaustives et des cas de validation réservés et figés.

Le projet est en phase pré-1.0 (0.8.0 sur TestPyPI) ; l’API peut encore évoluer. La feuille de route couvre les plans à remplissage de l’espace, les plans bayésiens I/D, la puissance par simulation pour les modèles linéaires généralisés, l’analyse par moindres carrés et REML, TorchOED Studio, les plans bayésiens et minimax sur GPU, puis la version 1.0 sur PyPI. Consultez la [feuille de route](docs/VISION.md) et la [matrice des fonctionnalités](docs/CAPABILITY_MATRIX.md) pour distinguer les fonctions disponibles des travaux prévus.

[Démo de TorchOED Studio](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

## Licence

[MIT](LICENSE)
