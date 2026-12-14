from collections import Counter

import pytest
import torch
from research import emit_stream_renderings as emit, read_stream_renderings as read
from test_stream_written_page import Sensor, tiny, page, pen, dec, action, glyphs


def test_blind_atlas_and_blank():
    src = page.Page.query(glyphs())
    reply = page.Answer.render(
        src,
        dec.Emission(
            tuple(action(pen.DRAW, value=i) for i in (1, 0, 2))
            + (action(pen.LIFT, 2, 3), action(pen.HALT)),
            "eos",
        ),
    )
    data = dict(raw="πwQxy", cells=5, emissions=3, confidence=[[0, 0.8], [1, 0.1], [2, 0.9]])
    bank = read.dictionary("春空白", [bytes([1] * 256), bytes(256), bytes(256)])
    counts = Counter()
    out = read.match(data, reply, bank, counts, require=False)
    assert out["raw"] == "春\ufffc\ufffcxy" and out["low"] == 2
    assert counts == dict(unique=1, alias=1, outside=1, white=1, disagree=1, generated=3)
    with pytest.raises(ValueError, match="outside"):
        read.match(data, reply, bank, Counter(), require=True)
    assert (
        data["raw"] == "πwQxy"
        and not read.match(
            dict(raw="", confidence=[], cells=0, emissions=0), None, bank, Counter(), require=True
        )["raw"]
    )


def test_cannot_borrow_arms():
    with pytest.raises(ValueError):
        read.bindings("uniform", {"first": "X", "uniform": "Y"})
    with pytest.raises(ValueError):
        emit.tasks("hybrid")
    with pytest.raises(ValueError):
        emit.paths("distance", "illustrated")
    with pytest.raises(ValueError):
        emit.bindings("first", "a", "b")
    assert emit.tasks("distance") == emit.tasks("address") == ("exam", "search")


def test_unmodified_and_directional_cache():
    torch.manual_seed(9)
    writer = page.Writer(Sensor().eval().requires_grad_(False), tiny().eval())
    example = page.Page.query(glyphs(), passage=page.Folio(glyphs().cells * 5))
    pages = [example, page.Page.query(glyphs())]
    output = emit.rendering("uniform", writer).write_batch(writer, pages, maximum=7)
    assert emit.first.CameraCache(writer.camera).write_batch(writer, pages, maximum=7) == output
    for arm in ("first", "last"):
        cache = emit.rendering(arm, writer)
        result = cache.write_batch(writer, pages, maximum=7)
        assert len(result) == 2 and result == cache.write_batch(writer, pages, maximum=7)
        for q, ans in zip(pages, result, strict=True):
            assert emit.first.record.read(q, emit.first.record.write(q, ans)) == ans
