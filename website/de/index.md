# TorchOED (Deutsch)

[English](../index.md) · [简体中文](../zh/index.md) · [Français](../fr/index.md) · **Deutsch**

![TorchOED](../assets/torchoed-banner.png)

**Optimale Versuchsplanung mit PyTorch — ein Effizienzzertifikat für jeden optimalen Versuchsplan.**

TorchOED hilft bei der Auswahl der durchzuführenden Versuche: D-, A- und I-optimale Pläne, Block- und Spaltanlagenversuche (Split-Plot), Mischungsversuche, Screening- und Wirkungsflächenpläne, raumfüllende Pläne, Teststärke und Diagnostik. Eine einheitliche Tensor-API ermöglicht auch die Arbeit mit PyTorch-Modellen. Jeder optimale Versuchsplan besitzt eine mathematisch bewiesene Effizienzuntergrenze.

!!! info "Projektstatus"
    Version 0.8.0 ist eine Vorabversion auf [TestPyPI](https://test.pypi.org/project/torchoed/). Die API kann sich vor Version 1.0 noch ändern. Python ab 3.11 und PyTorch ab 2.2 sind erforderlich.

## Installation

```sh
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchoed==0.8.0
```

Oder aus dem Quellcode:

```sh
git clone https://github.com/JohnnyZPiggy/TorchOED.git
cd TorchOED
python -m pip install -e .
```

## Einen D-optimalen Versuchsplan wählen

Für ein vollständiges quadratisches Modell werden sieben Versuche aus einem Gitter mit zwei Faktoren und je drei Stufen ausgewählt:

```python
import torch
from torchoed import full_factorial, polynomial_features, optimal_design
C = full_factorial((3, 3)).double() - 1
F = polynomial_features(C, 2)
result = optimal_design(F, 7, criterion="D", generator=torch.Generator().manual_seed(0))
print(result["ids"].tolist(), result["objective"], result["efficiency_lower_bound"])
```

`ids` enthält die Indizes der ausgewählten Zeilen von F; beim D-Kriterium ist `objective` die durch die Suche erzielte Log-Determinante. `efficiency_lower_bound` ist eine zertifizierte untere Schranke, nicht die tatsächlich erreichte Effizienz und kein Beweis globaler Optimalität. Die Suche verwendet zulässige Neustarts mit festgelegtem Zufallsstartwert. Erstellen Sie den Zufallsgenerator mit demselben Startwert neu, um den Aufruf zu reproduzieren.

## Weiterführende Dokumentation

Die ausführliche Dokumentation ist derzeit auf Englisch verfügbar:

- [Optimalitätskriterien](../criteria.md)
- [Planergänzung und Nebenbedingungen](../augmentation.md)
- [PyTorch-Modelle und sequenzielle Versuche](../closed_loop.md)
- [Industrielle Versuchsplanung](../industrial.md)
- [Raumfüllende Versuchspläne](../space_filling.md)
- [Vergleich mit PyDOE](../pydoe.md)
- [Leistungsvergleich und Validierung](../benchmarks.md)
- [API-Referenz](../api.md)

[Vollständige Projektübersicht auf Deutsch auf GitHub](https://github.com/JohnnyZPiggy/TorchOED/blob/main/README.de.md).

## TorchOED Studio

[Replay-Demo (E1 ChemReact, E2 Oats)](https://johnnyzpiggy.github.io/TorchOED/studio/?replay)

**Studio lokal ausführen** (in einer lokalen Kopie des Repositorys):

```bash
pip install -e . -e studio
torchoed-studio --port 8000
```

Öffnen Sie <http://127.0.0.1:8000>. Der Server ist ausschliesslich an 127.0.0.1 gebunden. Studio verwendet nur öffentliche Funktionen von `torchoed`; es gibt keinen gehosteten Server.
