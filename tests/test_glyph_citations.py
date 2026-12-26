"""The local font changes the emitted material before the next model input."""

from pathlib import Path
import numpy as np
import pytest
from test_visual_library import sign
from test_inline_glyphs import drive
from equisymbol.visual_dialogue import glyph_citations as gc, volume, surface

pytestmark = pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").is_file(),
    reason="requires local vocabulary",
)


@pytest.fixture(scope="module")
def table():
    return volume.Table("Sheet", tuple(sign(i, "ABC"[i]) for i in range(3)))


def test_printed_and_drawn(table):
    words = surface.partner().joint.alphabet
    message = "The 2nd mark [3] and 水[1] [9]"
    values = [*words.encode(message), surface.STOPS[-1]]
    for pictured in (False, True):
        pen = gc.Pen(table, pictured=pictured)
        seen = []

        def emit(i, stroke):
            assert len(pen.inputs) == i
            seen.append(stroke)

        history = [pen.step(drive(v), before_feedback=emit) for v in values]
        assert history == values
        reply = pen.finish()
        assert reply.text(table, address=True) == message
        assert reply.mixed.path == tuple(seen)
        if pictured:
            assert [j for _, j in reply.citations] == [3, 1]
            assert reply.text(table) == "The 2nd mark [\ufffc] and 水[\ufffc] [9]"
            assert [q.surface.cells[0] for q in seen if q.boundary == "picture"] == [
                table.rows[i].ink for i in (2, 0)
            ]
        else:
            assert reply.text(table) == message and not reply.citations
        with pytest.raises(ValueError):
            pen.step(drive(0))


def test_intervention(table):
    ps = gc.Pen(table)
    words = surface.partner().joint.alphabet
    (leader,) = words.encode("[")
    ps.step(drive(leader))
    a, b = ps.ids.digits[:2]
    ps.step(drive(a))
    event = ps.pen.path[-1]
    wrong = gc.Pen(table)
    with pytest.raises(ValueError):
        wrong.observe(event)
    pen = gc.Pen(table)
    pen.step(drive(leader))
    stroke = surface.Stroke(type(event.surface)((table.rows[1].ink,)), "picture", 1)
    assert pen.observe(stroke) == b
    assert pen.step(drive(a)) == a and pen.pen.path[-1].boundary == "word"
    assert pen.finish().text(table, address=True) == "[21"


def test_law_is_permutation(table):
    rng = np.random.default_rng(7)
    ids = gc.alphabet()
    x = rng.normal(size=surface.SIZE)
    orig = gc.project(x, ids, len(table.rows), False)
    for i in range(1, 10):
        z = gc.project(x, ids, i, True)
        np.testing.assert_array_equal(
            z[list(ids.pictures[:i])], orig[list(ids.digits[:i])]
        )
        np.testing.assert_array_equal(np.sort(z), np.sort(orig))
        assert np.isneginf(z[list(ids.digits[:i])]).all()


def test_recover_entire_chain(table):
    from io import BytesIO
    from zipfile import ZipFile
    from research.inline_glyphs import traces
    from research.visual_dialogue import common as c
    from research.visual_library import ledger
    from research.glyph_citations import seal

    for n in (0, 120):
        pen = gc.Pen(table)
        words = surface.partner().joint.alphabet
        (punct,) = words.encode("!")
        for code in [*words.encode("中文 [2] 3!"), *[punct] * n, surface.STOPS[-1]]:
            pen.step(drive(code))
        out = pen.finish()
        data = BytesIO()
        with ZipFile(data, "w") as z:
            cell = dict(
                answer=traces.archive(z, set(), out.mixed),
                input=ledger.summary(table),
                sites=out.citations,
                inputs=out.inputs,
                mode=out.mode,
            )
        stored = c.orjson.loads(c.orjson.dumps(cell))
        with ZipFile(data) as z:
            again = seal.decode(z, set(), stored, table)
            assert (
                again.inputs == out.inputs
                and again.mixed.packet.payload == out.mixed.packet.payload
            )
            stored["sites"][0][1] += 1
            with pytest.raises(ValueError):
                seal.decode(z, set(), stored, table)
