import pytest
from . import seal as s


def test_camera_requires_source_only_and_obeys_logits():
    decisions = {}
    line = dict(camera="lines", logit=0.0)
    s.bind_camera(decisions, "page", line | dict(text="abc"))
    s.bind_camera(decisions, "page", line | dict(text="other"))
    assert decisions == {"page": line}
    for row in [
        dict(camera="scan", logit=0.0),
        dict(camera="lines", logit=2.0),
        dict(camera="scan", logit=float("inf")),
        dict(camera="scan", logit=1.0),
        dict(camera="lines", logit=-0.5),
    ]:
        with pytest.raises(ValueError):
            s.bind_camera(decisions, "page", row)
    with pytest.raises(ValueError):
        s.bind_camera(decisions, "new", dict(camera="scan", logit=-0.2))
    s.bind_camera(decisions, "new", dict(camera="scan", logit=1.0))


def test_same_spelling_can_hide_changed_evidence():
    true = dict(
        camera="lines",
        logit=-1,
        stop="interval",
        text="same",
        original="aaa",
        visual="bbb",
        start=2,
        end=6,
        unknown=[],
        locations=[],
        status="ok",
    )
    assert s.check_clock(dict(ns=1, reply=true), true)
    for k, v in [
        ("original", "different"),
        ("start", 45),
        ("camera", "scan"),
        ("locations", [[0, 0, 1, 1]]),
    ]:
        assert not s.check_clock(dict(ns=6, reply={**true, k: v}), true)
    for n in (0, True, None, 1.5):
        with pytest.raises(ValueError):
            s.check_clock(dict(ns=n, reply=true), true)
