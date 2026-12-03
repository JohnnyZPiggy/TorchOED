# TorchOED (français)

[English](../index.md) · [简体中文](../zh/index.md) · **Français** · [Deutsch](../de/index.md)

![TorchOED](../assets/torchoed-banner.png)

**Plans d’expériences optimaux avec PyTorch — un certificat d’efficacité pour chaque plan optimal.**

TorchOED aide à choisir les expériences à réaliser : plans D-, A- et I-optimaux, plans en blocs, parcelles divisées (split-plot), mélanges, criblage et surfaces de réponse, remplissage de l’espace, puissance statistique et diagnostics. Une API tensorielle unique permet également de travailler avec des modèles PyTorch. Chaque plan optimal est accompagné d’une borne inférieure démontrée de son efficacité.

!!! info "État du projet"
    La version 0.8.0 est une préversion disponible sur [TestPyPI](https://test.pypi.org/project/torchoed/). L’API peut encore évoluer avant la version 1.0. Python 3.11 et PyTorch 2.2 au minimum sont nécessaires.

## Installation

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.8.0
```

Ou depuis le code source :

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## Choisir un plan D-optimal

Sélectionnons sept essais sur une grille de deux facteurs à trois niveaux pour un modèle quadratique complet :

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

`ids` contient les indices des lignes de F sélectionnées ; pour le critère D, `objective` est la valeur du log-déterminant obtenue par la recherche. `efficiency_lower_bound` est une borne inférieure certifiée, et non l’efficacité atteinte ni une preuve d’optimalité globale. La recherche utilise des redémarrages admissibles avec une graine aléatoire ; recréez le générateur avec la même graine pour reproduire l’appel.

## Pour aller plus loin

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

## TorchOED Studio

[Démo de relecture (E1 ChemReact, E2 Oats)](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**Exécuter Studio localement** depuis une copie du dépôt :

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

Ouvrez <http://127.0.0.1:8000>. Le serveur écoute uniquement sur 127.0.0.1. Studio utilise exclusivement les fonctions publiques de `torchoed` ; aucun serveur distant n’est hébergé.
