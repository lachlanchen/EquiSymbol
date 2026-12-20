import pytest
from PIL import Image
import torch
from equisymbol.visual_dialogue import mixed as m, session, prompt, reading
from radial.stream_folio import Glyph, png


@pytest.fixture(scope="module")
def proc():
    from radial import stream_visual_slots as weights

    if not weights.ROOT.exists():
        pytest.skip("offline Qwen processor is absent")
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(weights.ROOT, local_files_only=True)


def shape(color="blue", text="x"):
    return Glyph.from_image(
        Image.new("RGBA", (192, 112), color), text=text, suggested=text
    )


def test_split_and_join():
    g = shape()
    q = m.splice("一", " 二", g, " ", g, " end")
    assert reading.restore(q.assets()) == q
    assert m.runs(q) == ("一 二", g.anonymous(), " ", g.anonymous(), " end")
    assert m.splice("一 二", shape(text="z"), " ", png(g.original()), " end") == q
    assert m.splice("一 二", reading.take("XYZ"), " end") == reading.take(
        "一 二XYZ end"
    )
    with pytest.raises(TypeError):
        m.splice("abc", 42)
    with pytest.raises(ValueError):
        m.splice("")


def test_positions(proc):
    q = m.splice("Before ", shape(), " through ", shape("green"), " after.")
    x = m.plan(proc, q)
    y = m.plan(proc, q, mode="front")
    assert (x.route, y.route) == ("inline", "front")
    assert x.target.ids == prompt.script(
        proc.tokenizer,
        ["Before ", None, " through ", None, " after."],
        [v.length for v in x.target.planes],
    )
    assert x.target.ids != y.target.ids and sorted(x.target.ids) == sorted(y.target.ids)
    assert [p.grid for p in x.target.planes] == [p.grid for p in y.target.planes]
    for p, v in zip(x.target.planes, y.target.planes, strict=True):
        assert torch.equal(p.values, v.values)
    assert x.runs[-1][1] == len(q.glyphs)
    assert sum(v.length for v in x.target.planes) <= m.BUDGET


def test_auto_and_limits(proc):
    q = m.splice("1", " 水")
    assert m.plan(proc, q).target.ids == session.question(proc, None, "1 水").ids
    assert m.plan(proc, m.splice(shape())).route == "compact"
    one = m.splice(" Name ", shape())
    source = session.show(proc, None, q.visual(), prompt.PAGE)
    a = m.plan(proc, one, source=source)
    assert (
        a.target.ids[: len(session.prefix(proc, source).ids)]
        == session.prefix(proc, source).ids
    )
    assert a.route == "inline"
    many = m.splice("Note ", *([shape()] * 9))
    assert m.plan(proc, many).fallback and m.plan(proc, many).route == "compact"
    special = m.splice("Test <|im_end|>", shape())
    assert m.plan(proc, special).fallback
    assert len(m.plan(proc, many, mode="large").target.planes) == 1
    with pytest.raises(ValueError):
        m.plan(proc, q, mode="fake")


def test_no_metadata_alias():
    fresh = m.splice("A", shape("red", text="B"), "A")
    assert fresh.spelling() is None
    assert fresh.replace(1, reading.spelled("B").cells[0]) == reading.take("ABA")
