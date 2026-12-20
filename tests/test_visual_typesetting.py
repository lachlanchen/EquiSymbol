from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from PIL import Image
from equisymbol.visual_dialogue import ink, volume, letterpress as m


def tray(s="print 文字"):
    a = m.Glyph.from_image(volume.strip(s))
    b = m.Glyph.from_image(Image.new("L", (16, 14), 18))
    return m.Tray.print(NS(rows=(NS(ink=a, reading=s), NS(ink=b, reading=None))))


def test_emitted_feedback():
    t = tray()
    p = m.Pen(t)
    assert p.write([1, 3, 2], 0) == 1
    assert p.write([0, 3, 2], 0.01) == 1
    assert p.write([0, 3, 4], 10) == 2
    assert p.write([0, 0, 0], 1) == 0
    r = p.finish()
    atlas = {ink.letter(c).digest: (c,) for c in "print 文字"}
    assert [k.get("text") for k in r.inspect(t, atlas)] == [None, "print 文字", None]
    assert t.emit(1, True) == ink.typeset("print 文字").strip_labels()
    assert r.stop == "stop" and r.lengths == (1, 8, 1, 0)
    with pytest.raises(ValueError):
        replace(r, lengths=(1, 7, 1, 0)).inspect(t, atlas)
    with pytest.raises(ValueError):
        replace(r, actions=r.actions[::-1]).inspect(t, atlas)
    with pytest.raises(ValueError):
        p.write([0, 0, 1], 0)


def test_aliases_unsupported():
    t = tray("A")
    g = t.types[0].cells[0]
    assert m.letter(g, {}) is None
    assert m.letter(g, {g.digest: ("a", "A")}) is None
    assert m.letter(g, {g.digest: ("a",)}) is None
    with pytest.raises(ValueError):
        m.Tray(t.images, (ink.typeset("a"), None))
    with pytest.raises(ValueError):
        m.Tray(t.images, (t.emit(1), None))
    with pytest.raises(ValueError):
        t.emit(2, True)
    with pytest.raises(ValueError):
        t.emit(0, True)
    with pytest.raises(ValueError):
        t.receive(ink.typeset("wrong"))
    with pytest.raises(ValueError):
        m.winner(t, [1, 2, 3], float("nan"))


def test_stop():
    t = tray()
    p = m.Pen(t)
    assert p.write([1, 0, 0], 100) == 0
    assert p.finish().inspect(t) == []


def test_long():
    t = tray("This is printed on two or more lines in the dictionary. 很长很长的对话。")
    assert t.images[0].height > 44 and m.crop(t.types[0]) == t.images[0]
