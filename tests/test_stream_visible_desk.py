"""Falsify the loopback visible-layer replay before using fitted models."""

from pathlib import Path
from types import SimpleNamespace
from threading import RLock

import numpy as np
import orjson
import pytest
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_desk import decode
from radial.stream_exchange import loads
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible_desk import Microscope, run
from radial.stream_visible_law import Index
from radial.stream_visible_decode import Pen


def test_replay_follows_only_an_offered_pixel():
    a = Alphabet(Spellings(Tiles.load()), (b"a", b"ax", b"y", b"b", b"c", b"d", b"e"), None)
    book = Index(Joint(a), (7, 9)).book()
    weights = np.array([0.3, 0.3, 0.31, 0.025, 0.025, 0.018, 0.012, 0.01, 0.0, 0.0])
    scores = np.log(weights, where=weights > 0, out=np.full(10, -np.inf))

    def use(edits=(), seed=b"A", policy="path"):
        screen = Microscope(policy, seed, edits)
        impression = book.walk(book.law(scores), policy, lambda f, m: screen.watch(0, f, m))
        return book.receive(impression), screen.check([impression])

    base, v = use()
    assert base == 2 and not v["edited"]
    assert use(policy="mass")[0] == 0
    f = v["frames"][0]
    changed = dict(at=0, prefix=f["prefix"], edge=f["mass_winner"])
    pick, w = use([changed])
    assert pick == 0 and w["edited"] and len(w["frames"]) == 2
    assert w["frames"][0]["logp"] == pytest.approx(np.log(0.6))
    with pytest.raises(ValueError, match="prefix"):
        use([changed], b"B")
    for bad in (
        dict(changed, edge="close"),
        dict(changed, edge="1" * 64),
        dict(changed, at=32),
        dict(changed, at=True),
        dict(changed, edge=a.spelling.cell("e").digest),
    ):
        with pytest.raises(ValueError):
            use([bad])
    with pytest.raises(ValueError):
        use([changed, changed])


def test_loopback_real_native_network_with_repeated_glyphs(monkeypatch):
    from radial.stream_illustrate import Edition
    from radial.stream_interleaved import Adapter, Scores
    from radial.stream_language import StreamLM, LanguageConfig
    from radial.stream_illustrated_writer import Illustrator
    import radial.stream_illustrated_writer as writing

    torch.manual_seed(148000)
    joint = Joint(
        Alphabet.native(
            Spellings(Tiles.load()), StreamCodec.load(Path("models/glyph-stream/bytes.json"))
        )
    )
    model = (
        StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=64))
        .eval()
        .requires_grad_(False)
    )
    module = Edition(model.cfg, Adapter(model.cfg, 8), copy=True)
    agent = SimpleNamespace(
        joint=joint, model=SimpleNamespace(language=model, shelf=True), guard=RLock()
    )
    photo = Glyph(2, 2, bytes(range(16)))
    marks = Folio((photo, Glyph(2, 2, bytes(range(2, 18))), photo))
    monkeypatch.setattr(
        writing, "measure", lambda model, cells, views: (torch.zeros(len(cells), 8), None)
    )
    monkeypatch.setattr(Scores, "best", lambda self: pytest.fail("flat read"))
    actor = Illustrator(agent, module, SimpleNamespace(model=None, views=1), "pointer")
    desk = SimpleNamespace(
        writers=dict(reference=actor),
        optical_decoders=dict(reference=None),
        features=None,
        signature="test",
    )
    q = SimpleNamespace(
        seen=SimpleNamespace(folio=marks),
        question=SimpleNamespace(folio=joint.alphabet.spelling.render(b"say")),
        history=(),
    )
    request = dict(route="reference", visible="path", input={"text": "fixture"})
    events = []

    def send(event):
        assert event["event"] == "marks" and "actions" not in event
        events.append(event)

    original = Pen.choose

    def before(self, step):
        before = len(events)
        result = original(self, step)
        assert len(events) == before + 1
        return result

    monkeypatch.setattr(Pen, "choose", before)
    reply = run(desk, q, request, send)
    assert orjson.loads(orjson.dumps(reply))["menu"]["frames"]
    check = reply["trace"]["source_comparison"]
    assert check["status"] == "unverified" and not check["slots"]
    for record in check["outputs"]:
        assert record["input"] == [j for j, g in enumerate(marks.cells) if g.digest == record["pixels"]]
        assert not record["stages"]
    with pytest.raises(ValueError, match="catalogue"):
        run(desk, q, dict(request, catalogue="default"), send)
    with pytest.raises(ValueError, match="both writers"):
        run(desk, q, dict(request, catalogue="native"), send)
    assert reply["trace"]["source"] == [marks.cells[0].digest, marks.cells[1].digest]
    assert len(reply["trace"]["actions"]) == len(events)
    pre = joint.read(loads(decode(reply["pre"]["eqg"]), joint)).cells
    assert pre.fingerprint == reply["trace"]["visual"]
    f = reply["menu"]["frames"][0]
    edit = dict(
        at=0,
        prefix=f["prefix"],
        edge=next(k for k, _ in f["options"] if k != f["chosen"] and k in reply["menu"]["images"]),
    )
    alt = run(desk, q, dict(request, choices=[edit]), send)
    assert alt["menu"]["edited"]
    assert alt["menu"]["frames"][0]["chosen"] == edit["edge"]
    assert alt["trace"]["visual"] != reply["trace"]["visual"]
    with pytest.raises(ValueError, match="prefix"):
        run(desk, q, dict(request, choices=[edit], capture="print"), send)
    assert run(desk, q, request, send)["trace"] == reply["trace"]
