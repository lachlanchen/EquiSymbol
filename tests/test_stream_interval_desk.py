"""Raw reader UI integration. All drawings are local test fixtures."""

from __future__ import annotations
from base64 import b64decode
from types import SimpleNamespace
from threading import RLock

from PIL import Image
import pytest
import torch

from radial.stream_desk import Desk, packet
from radial.stream_selection_base import Core, Selector, lexicon
from radial.stream_visual_answer import Reader
from radial.stream_folio import Glyph, Folio
from radial.stream_edges import Edges


@pytest.fixture(scope="module")
def desk():
    codec, joint = lexicon()
    torch.manual_seed(154)

    def capture(x):
        if isinstance(x, str):
            return joint.alphabet.spelling.render(x.encode())
        return joint.read(x).cells

    def see(x, q):
        return SimpleNamespace(
            seen=SimpleNamespace(folio=capture(x)),
            question=SimpleNamespace(folio=capture(q)) if q is not None else None,
        )

    holder = SimpleNamespace(
        passage=Reader(Core(Selector("optical").eval()), codec, joint),
        agent=SimpleNamespace(joint=joint, guard=RLock(), see=see),
        features=None,
        inspect_stream=lambda q: packet(joint, q.seen.folio),
    )
    return holder


@pytest.mark.parametrize("pool", [True, False])
def test_anonymous_transport(desk, pool):
    g = Glyph.from_image(Image.new("RGBA", (70, 8), (0, 2, 4, 99)), text="B")
    f = Folio((g.anonymous(),))
    events = []
    request = dict(
        op="generate",
        route="passage",
        input={"eqg": packet(desk.agent.joint, f)["eqg"]},
        question={"text": "Which drawing?"},
        pool=pool,
    )
    Desk.handle(desk, request, events.append)
    assert [m["event"] for m in events] == ["surface", "result"]
    s, r = events
    assert s["data"]["eqg"] == r["output"]["eqg"] and s["data"]["fingerprint"] == f.fingerprint
    assert r["trace"]["selection"]["anonymous"] == [0]
    assert r["raw"] is None and r["reading"] == "\ufffc"
    addr, d = Edges.receive(b64decode(r["trace"]["code"]))
    assert d == (0, 0) and addr == Edges(0, 1)
    assert r["trace"]["selection"]["probability"] == 1
    assert bool(r["trace"]["group"]) == pool


def test_title_and_rejections(desk):
    events = []
    q = dict(op="generate", route="passage", input={"text": "language"})
    Desk.handle(desk, q, events.append)
    row = events[-1]
    assert row["trace"]["route"] == "subject"
    assert row["reading"] in q["input"]["text"]
    for v in (dict(pool=1), dict(bias=1), dict(question={"text": "x" * 953})):
        with pytest.raises(ValueError):
            Desk.handle(desk, {**q, **v}, events.append)
