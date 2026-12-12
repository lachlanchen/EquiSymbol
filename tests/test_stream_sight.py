"""Verify the live picture actions, unassigned pixels and second input."""

from types import SimpleNamespace as Pair
from threading import RLock
import pytest
import orjson
from PIL import Image
from radial.stream_capture import Capture
from radial.stream_desk import mixed, decode
from radial.stream_exchange import loads
from radial.stream_folio import Folio, Glyph
from radial.stream_sight import Sight
from radial.stream_inline import Mark
from radial.stream_unified import Query

import test_stream_mixed_writer

writer = test_stream_mixed_writer.writer


def sample():
    image = Image.new("RGBA", (61, 25), (253, 253, 248, 255))
    for i in range(1, 18):
        image.putpixel((27 + i, 12 + (i % 4)), (227, 0, 4, 222))
    view = Pair(orientation=Pair(turns=0), deskew=0)
    cells = tuple(
        Glyph.from_image(image.crop(r), box=r, method="ink", suggested=s)
        for r, s in [((0, 0, 20, 24), "古"), ((22, 0, 41, 23), "A"), ((41, 0, 60, 24), "字")]
    )
    return image, Capture(view, Folio(cells), "camera", image, image)


def test_automatic_intermediate_reading(writer):
    im, seen = sample()
    joint = writer.joint

    def capture(x):
        if x is im:
            return seen, {}
        if isinstance(x, str):
            x = joint.alphabet.spelling.render(x.encode())
        return Capture(Pair(), x, "folio"), {}

    def query(x, y, history=()):
        first, a = capture(x)
        second, b = capture(y)
        return Query(first, second, history, (a, b))

    agent = Pair(joint=joint, see=query, guard=RLock(), _capture=capture)
    drawn = (23, 2, 46, 21)
    surface = Sight(agent, Pair(candidates=lambda image: (Mark(drawn, 0.95),)))
    answer = surface.see(im, im)
    assert answer.original.seen is seen and answer.original.question is seen
    assert answer.query.question.folio == answer.query.seen.folio
    f = answer.query.seen.folio
    assert f.project() == "古\ufffc字"
    for x in answer.audit():
        assert x["picture_positions"] == (1,) and x["origins"] == (0, None, 2)
    assert f.cells[1].rgba == im.crop(drawn).tobytes()
    assert surface.see(f, "why?").audit() == [None, None]
    plain = Sight(agent, Pair(candidates=lambda image: ()))
    assert plain.see(im, f).query.seen is seen
    assert plain.see(im, f, project=True).query.seen.folio.project() == "古A字"


def test_loopback_edit(writer):
    im, _ = sample()
    a, b = map(Glyph.from_image, [im, im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)])
    q = Query(Pair(folio=Folio((a, b, a))), None, (), ())
    sent = []

    def call(bias):
        return mixed(writer, q, None, dict(route="mixed", limit=2, bias=bias), writer.joint, sent.append)

    first = call(None)
    second = call(dict(occurrence=1, step=0, nats=8.0))
    f = writer.joint.read(loads(decode(second["output"]["eqg"]), writer.joint)).cells
    assert first["output"]["objects"] == ((0, 0), (1, 0))
    assert [g.rgba for g in f.cells] == [b.rgba, a.rgba]
    assert second["trace"]["intervention"]["affected_steps"] == [0]
    assert [s["digest"] for s in sent] == [a.digest, a.digest, b.digest, a.digest]
    assert len(second["thumbs"]) == 2 and len(second["trace"]["occurrences"]) == 3
    assert len(orjson.loads(orjson.dumps(second))["trace"]["steps"][0]["conditional"]) == 3
    for bad in [
        {"occurrence": True, "step": 0, "nats": 10},
        {"step": 1},
        {"occurrence": 0, "step": 2, "nats": 4},
    ]:
        with pytest.raises(ValueError):
            call(bad)
