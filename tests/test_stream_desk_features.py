"""Separate the loaded weights, the pixels, and a visitor's reading of one glyph."""

from threading import RLock
from types import SimpleNamespace
import numpy as np
from PIL import Image
import orjson
import pytest
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_desk import Desk, packet, decode, b64, mark
from radial.stream_folio import Folio, Glyph
from radial.stream_brush import Brush
from radial.stream_brush_field import DeferredReader
from radial.stream_feature_carrier import FeatureCamera, Plane
from radial.stream_feature_bridge import Bridge
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_desk_features import observation


@pytest.fixture(scope="module")
def art():
    torch.set_num_threads(1)
    joint = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    agent = SimpleNamespace(joint=joint, model=SimpleNamespace(), guard=RLock())
    net = Brush(24956, 128).eval().requires_grad_(False)
    camera = FeatureCamera(
        DeferredReader(net, [chr(i + 0x20000) for i in range(24956)], 0.85), "23" * 32
    )
    alpha = np.random.default_rng(2020).integers(0, 256, size=(27, 23, 4), dtype=np.uint8)
    alpha[7, 8] = [112, 41, 22, 0]
    j = Glyph.from_image(Image.fromarray(alpha))
    return Desk(agent, {}, books=False, features=Bridge(camera)), j


def call(app, **q):
    out = []
    app.handle(q, out.append)
    assert len(out) == 1
    return orjson.loads(orjson.dumps(out[0]))


def test_edit_no_label_injection(art):
    app, g = art
    j = app.agent.joint
    sample = Folio((g, g, *j.alphabet.spelling.render("声".encode()).cells))
    w = packet(j, sample, features=app.features)
    feat = w["features"]
    assert feat["slots"] == (0, 0, 1) and feat["features"] == 2 and feat["processed"] == 3
    wire = feat["wires"]["0"]
    item = call(app, op="cell", input=dict(eqg=w["eqg"]), index=1, eqv=wire)
    f = item["feature"]
    assert item["sha"] == g.digest == f["digest"] and not f["edited"] and len(f["vector"]) == 128
    assert f["eqv"] == wire
    new = call(app, op="feature", eqv=wire, digest=g.digest, character=chr(0x20008))
    assert new["feature"]["edited"] and new["feature"]["hypothesis"] == chr(0x20008)
    assert new["value"]["eqg"] == item["value"]["eqg"]
    assert new["value"]["items"][0]["text"] is None
    orig = call(app, op="feature", eqv=new["feature"]["eqv"], character=None)
    assert orig["feature"] == f
    assert j.read(mark(app.agent, dict(eqg=new["value"]["eqg"]))).cells.cells[0].rgba == g.rgba
    with pytest.raises(ValueError):
        mark(app.agent, dict(eqv=wire))
    with pytest.raises(ValueError):
        call(app, op="feature", eqv=wire, answers="x")
    with pytest.raises(ValueError):
        call(app, op="cell", input=dict(eqg=w["eqg"]), index=2, eqv=wire)


def test_restore_without_stored_reader(art):
    app, g = art
    data = app.features.convey(Folio((g,))).at(0)
    with pytest.raises(ValueError):
        observation(None, data[:-1] + bytes([data[-1] ^ 1]))
    vis, info = observation(None, data)
    assert vis.cells[0].rgba == g.rgba and not info["available"]
    assert info["hypothesis"] is None
    with pytest.raises(ValueError):
        observation(None, data, intervention=True, value="A")
    from dataclasses import replace

    other = replace(Plane.from_bytes(data), model=b"\0" * 32).to_bytes()
    y = call(app, op="feature", eqv=b64(other))
    assert y["feature"]["reason"] == "incompatible" and y["feature"]["digest"] == g.digest
    assert decode(y["feature"]["eqv"]) == other
    assert y["value"]["known"] == 0


def test_size_limits_and_offsets(art, monkeypatch):
    app, g = art
    import radial.stream_desk_features as ext
    import radial.stream_feature_bridge as fb

    monkeypatch.setattr(ext, "MAX_EAGER", 8)
    monkeypatch.setattr(fb, "EXPOSE", 1)
    another = Glyph.from_image(Image.new("L", (3, 5), 127))
    sample = Folio((g, another, g))
    p = packet(app.agent.joint, sample, features=app.features)
    assert p["features"]["slots"] == (0, -1, 0)
    assert p["features"]["wires"] == {} and p["features"]["processed"] == 2
    for i, cell in enumerate(sample.cells):
        d = call(app, op="cell", index=i, input={"eqg": p["eqg"]})
        assert d["sha"] == cell.digest == d["feature"]["digest"] and d["feature"]["available"]
