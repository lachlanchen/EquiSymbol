import pytest
from collections import Counter
from types import SimpleNamespace

from PIL import Image, ImageDraw
from research import grade_stream_axis as test
from research import train_stream_axis as training
from radial.stream_run_camera import Plan


def row():
    return dict(
        whole=False,
        levels=[1, 2],
        proposal=2,
        checks=dict(corrected=True, checked=True, strict=False),
        old=dict(seconds=0.50, length=32),
        run=dict(seconds=0.02, length=2),
        seconds=dict(corrected=0.03, checked=0.04, strict=0.05),
    )


def test_admission_and_fallback_time():
    r = row()
    assert test.flags(r)["checked"]
    assert test.selected("checked", r) == dict(seconds=0.04, length=2)
    assert test.selected("strict", r) == dict(seconds=0.55, length=32)
    with pytest.raises(AssertionError):
        test.flags(dict(r, levels=[1, None]))
    with pytest.raises(AssertionError):
        test.flags(dict(r, proposal=1))
    with pytest.raises(AssertionError):
        test.flags(dict(r, whole=True))
    assert test.requirements(dict(one={}), [], {"text": Counter()}, "checked") == dict(sufficient=False)


def test_cut_and_veto():
    im = Image.new("RGBA", (50, 60), "white")
    d = ImageDraw.Draw(im)
    d.line((3, 8, 10, 12), "black", 3)
    d.line((32, 17, 40, 21), "black", 2)
    p = Plan(0, 2, 0.985, (25,))
    h = SimpleNamespace(plan=lambda q: p)
    who = SimpleNamespace(
        limit=19,
        sensor=SimpleNamespace(probability=lambda q: 0.9 if q.width < 26 else 0.02, threshold=0.86),
    )
    k, r = test.emit.choose(who, h, im)
    assert k == p and all(test.flags(r).values())
    for i in range(26, 50, 2):
        d.line((i, 0, i, 59), "black", 1)
    _, r = test.emit.choose(who, h, im)
    assert test.flags(r) == {"corrected": True, "checked": False, "strict": False}


def test_unsigned_cannot_restore():
    with pytest.raises(ValueError):
        training.verify("")
    with pytest.raises(ValueError):
        test.emit.check(None)
    with pytest.raises(AssertionError):
        training.order(dict(parameters=234318, updates=8191))
