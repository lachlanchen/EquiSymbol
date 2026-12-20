from types import SimpleNamespace as NS

import pytest
from equisymbol.visual_dialogue import verified as v


def test_gate(monkeypatch, tmp_path):
    release = tmp_path / "result"
    release.write_bytes(b'{"accepted":true}')
    monkeypatch.setattr(v, "RELEASE", release)
    with pytest.raises(ValueError):
        v.Verified.load(None)


def test_both_proposals_survive(monkeypatch):
    ordinary = NS(text="form", complete=True)
    optical = NS(title="z")
    monkeypatch.setattr(v.library, "titles", lambda *args: [ordinary])
    loc = v.subject.Point(None, None, None, optical)
    reader = NS(
        locator=NS(read=lambda img: loc), model=NS(trunk=None, proc=None), update=None
    )
    pic = v.verify_name.ink.compose(v.verify_name.ink.typeset("form word"))
    point, t = v.Verified.first(reader, NS(plane=None, picture=pic))
    assert point.match is optical and t is ordinary
    assert point.evidence.checked and point.evidence.route == "generated"
