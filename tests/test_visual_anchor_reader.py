import pytest
from equisymbol import atlas_reader as app


def test_gate(monkeypatch):
    flags = dict(answers=True, headings=True, gain=True, modern=False)
    x = dict(gates=flags, sources=app.SOURCES, accepted=False)
    monkeypatch.setattr(app.atlas, "checked", lambda p, h: x)
    with pytest.raises(ValueError, match="failed"):
        app.decision(None, False)
    assert not app.decision(None, True)["accepted"]
    x["accepted"] = True
    with pytest.raises(ValueError, match="Different"):
        app.decision(None, True)
    flags["modern"] = True
    assert app.decision(None, False)["accepted"]
    x["sources"] = "unrelated"
    with pytest.raises(ValueError, match="Different"):
        app.decision(None, True)
