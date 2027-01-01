"""Restore guards and the optional foreground menu."""

import pytest
from equisymbol.day import glance, paragraphs


def test_opt_in():
    ordinary = paragraphs.Desk(course=None).about()["lens"]
    assert glance.KEY not in ordinary["readers"]
    trial = glance.Desk(first=glance.KEY, course=None).about()["lens"]
    assert trial["default"] == glance.KEY
    assert trial["readers"][glance.KEY]["research"]
    assert trial["readers"][glance.KEY]["pin"] == glance.CERTIFICATE
    assert set(trial["readers"]) == set(ordinary["readers"]) | {glance.KEY}


def test_reject_changed_calibration():
    with pytest.raises(ValueError, match="calibration"):
        glance.strength(b'{"step":0}')


def test_restore_and_reuse(monkeypatch):
    sequence = []
    monkeypatch.setattr(
        glance, "load", lambda: sequence.append(object()) or sequence[-1]
    )
    desk = glance.Desk(first=glance.KEY, course=None)
    assert desk.load(glance.KEY)
    assert not desk.load(glance.KEY)
    assert sequence == [desk.engine]
