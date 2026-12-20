from PIL import Image
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue.volume import Table, Slot
from research.script_history import pages as p
import pytest


def specimen(n=5):
    keys = ["Mandarin", *reversed(p.ORDER[:n]), "strokes"]
    return Table(
        "水",
        tuple(
            Slot(k, k, Glyph.from_image(Image.new("RGB", (3, 8), (j, j, j))), ({},))
            for j, k in enumerate(keys)
        ),
    )


def output(t, reverse=False):
    return [t.rows[i - 1].field for i in p.positions(t, reverse)]


def test_physical_history():
    for n in range(3, 7):
        t = specimen(n)
        terms = p.views(t, "A")
        assert tuple(terms) == p.VIEWS
        for k, u in terms.items():
            assert output(u, True) == output(u)[::-1]
            assert all(1 <= i <= len(u.rows) for i in p.positions(u))
            if k == "shorter":
                assert len(output(u)) == n - 1
                assert output(u)[0] == p.ORDER[0] and output(u)[-1] == p.ORDER[n - 1]
            elif k == "empty":
                assert not output(u) and len(u.rows) == 2
            else:
                assert output(u) == list(p.ORDER[:n])
        assert p.positions(terms["move"]) != p.positions(terms["clear"])
        with pytest.raises(ValueError):
            p.views(specimen(2), "A")


def test_drop_limits():
    t = specimen(6)
    seen = set()
    for i in range(100):
        a, b = (p.study(t, str(i), v) for v in (False, True))
        assert a != t and output(a) == output(t)
        assert tuple(r for r in a.rows if r in b.rows) == b.rows
        seen.add(len(output(b)))
    assert seen == set(range(6))


def test_distinct_phrases():
    for lang in ("zh", "en"):
        for j in range(2):
            assert not set(p.TRAIN[lang][j]) & set(p.REVIEW[lang][j])
            for held in (True, False):
                assert "字" in p.ask("字", "aa", lang, bool(j), held)
