import torchoed


def test_every_public_name_has_a_docstring():
    missing = [name for name in torchoed.__all__ if not (getattr(torchoed, name).__doc__ or "").strip()]
    assert missing == []
