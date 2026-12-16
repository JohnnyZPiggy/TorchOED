import importlib
import inspect
import json
from pathlib import Path

MODULES = (
    "torchoed.causal",
    "torchoed.causal_budget",
    "torchoed.causal_confounding",
    "torchoed.quantum",
)


def snapshot() -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        for name, obj in sorted(vars(mod).items()):
            if not name.startswith("_") and inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                out[f"{mod_name}.{name}"] = [
                    [p.name, p.kind.name, repr(p.default) if p.default is not p.empty else ""]
                    for p in inspect.signature(obj).parameters.values()
                ]
    return out


def test_frozen_submodule_signatures_unchanged():
    assert snapshot() == json.loads(
        Path(__file__).with_name("api_submodule_signatures.json").read_text(encoding="utf-8")
    )


if __name__ == "__main__":
    Path(__file__).with_name("api_submodule_signatures.json").write_text(
        json.dumps(snapshot(), sort_keys=True, indent=1) + "\n", encoding="utf-8"
    )
