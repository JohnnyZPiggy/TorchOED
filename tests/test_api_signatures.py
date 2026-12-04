import inspect
import json
from pathlib import Path

import torchoed
from test_public_api import FROZEN


def snapshot() -> dict[str, list[list[str]]]:
    return {name: [[param.name, param.kind.name,
                    repr(param.default) if param.default is not param.empty else ""]
                   for param in inspect.signature(getattr(torchoed, name)).parameters.values()]
            for name in FROZEN}


def test_frozen_signatures_unchanged():
    assert snapshot() == json.loads(Path(__file__).with_name("api_signatures.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    Path(__file__).with_name("api_signatures.json").write_text(
        json.dumps(snapshot(), sort_keys=True, indent=1) + "\n", encoding="utf-8")
