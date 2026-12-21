"""Check both fixed input surfaces and physical score without touching the book."""

from types import SimpleNamespace
from research.pictured_catalogue import desk
from equisymbol.visual_dialogue import reading


def test_render_and_score():
    raw = desk.drawing(desk.QUESTIONS[1])
    assert desk.ink.photo(raw).width > 100
    source = reading.take(desk.QUESTIONS[0])
    restored = reading.take(reading.opaque(source.assets()["glyphs.eqg"]))
    assert desk.ink.visual_hash(source.picture()) == desk.ink.visual_hash(
        restored.picture()
    )

    def slot(field):
        return SimpleNamespace(field=field, ink=SimpleNamespace(digest=field))

    table = SimpleNamespace(
        title="木", rows=[slot(k) for k in ("other", "seal", "oracle", "bronze")]
    )
    data = dict(
        title=dict(name="木", certified=True),
        direction=dict(reverse=True),
        stop="stop",
        files={"question.png": "x"},
        trace=dict(marks=["seal", "bronze", "oracle"]),
        rows=[],
    )
    assert (
        desk.score(table, data, True)["exact"]
        and not desk.score(table, data, False)["exact"]
    )
    assert not desk.score(table, dict(data, stop="cap"), True)["exact"]
