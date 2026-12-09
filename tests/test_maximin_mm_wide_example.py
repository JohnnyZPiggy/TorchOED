import importlib.util
from pathlib import Path


def test_maximin_mm_wide_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "maximin_mm_wide.py"
    spec = importlib.util.spec_from_file_location("maximin_mm_wide", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.main()
    assert res["R"] <= mod.R_STAR + 1e-9
    assert res["R"] >= mod.R_STAR - 5e-4
    assert res["ratio_bound"] >= 0.995
    assert len(res["support"]) == 3
    for s, s_ref in zip(res["support"], mod.REF_SUPPORT):
        assert abs(s - s_ref) <= 0.01
    for m, m_ref in zip(res["masses"], mod.REF_WEIGHTS):
        assert abs(m - m_ref) <= 0.02
