import importlib.util
import math
from pathlib import Path


def test_michaelis_menten_maximin():
    path = Path(__file__).resolve().parents[1] / "examples" / "michaelis_menten_maximin.py"
    spec = importlib.util.spec_from_file_location("michaelis_menten_maximin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.main()
    x_star = (3.0 * math.sqrt(2.0) - 2.0) / 7.0
    R_star = 12.0 * math.sqrt(2.0) - 16.0
    assert len(res["support"]) == 2
    assert abs(res["support"][0] - x_star) <= 0.002
    assert abs(res["support"][1] - 1.0) <= 0.002
    assert all(abs(m - 0.5) <= 0.01 for m in res["masses"])
    assert sum(res["masses"]) >= 0.999
    assert R_star - 1e-5 <= res["R"] <= R_star + 1e-9
