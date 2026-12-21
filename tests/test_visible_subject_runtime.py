from types import SimpleNamespace
import pytest
from equisymbol.visual_dialogue import visible_subject as v, ink, shape_names


def proposed(s, cert=True):
    return SimpleNamespace(name=s, certified=cert)


def point(t=None):
    return SimpleNamespace(
        title=None if t is None else SimpleNamespace(text=t),
        match=None if t is None else SimpleNamespace(score=0.96),
    )


def test_approval():
    opts = dict(open=proposed("日"), closed=proposed("水"))
    points = dict(joint=point("木"), previous=point())
    a = v.choices(opts, points, (0.97,))
    assert a["closed"].name == "水"
    assert a["joint"].name == "木" and a["joint"].source == "fixation"
    assert a["open"].name == a["previous"].name == "日"
    assert v.choices(opts, points, (0.819999,))["previous"].name is None
    assert v.choices(opts, points, (0.82,))["previous"].name == "日"
    assert v.checked(point(), proposed("人", False), (0.99,)).name is None
    assert v.checked(point(), proposed("人"), None).name is None


def test_title_packet_and_miss():
    seen = []
    echo = SimpleNamespace(lookup=lambda k: seen.append(k))
    for key in ("木", "水", "火", "日", chr(0x20000)):
        letters = v.title_stream(key)
        assert letters.characters == (key,)
        assert v.entry(echo, letters) == (None, "missing")
        assert seen[-1] == key
    assert v.entry(echo, None) == (None, "unreadable")
    assert len(seen) == 5
    with pytest.raises(ValueError):
        v.title_stream("甲乙")
    # A shelf may normalize a lookup. That is not a distinct heading.
    alias = SimpleNamespace(lookup=lambda k: SimpleNamespace(head="林"))
    assert v.entry(alias, v.title_stream("木")) == (None, "missing")


def test_focus_canonical():
    im = ink.snapshot("日")
    labels, faces, tiles = zip(*shape_names.printed("木水日"), strict=True)
    import numpy as np

    alphabet = shape_names.Alphabet.make(labels, np.asarray(faces), np.stack(tiles))
    # The display includes a 16 px top margin and uses a 44 px tile for this face.
    p = alphabet.read(im, 30, 38)
    assert (
        p.title == "日"
        and p.score > 0.999
        and p.score - p.runner_up >= shape_names.MIN_GAP
    )
