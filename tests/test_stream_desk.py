"""No private scans, language weights, or desktop needed."""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from http.client import HTTPConnection
import threading
import numpy as np
from PIL import Image
import pytest
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_desk import (
    Desk,
    Loopback,
    alter,
    b64,
    decode,
    mark,
    packet,
    picture_trace,
    replace_column,
    require_int,
)
from radial.stream_drawing import Memory
from radial.stream_folio import Folio, Glyph, png
from radial.stream_raster import Tiles
from radial.stream_tape import Joint


@pytest.fixture(scope="module")
def assistant():
    torch.set_num_threads(1)
    codec = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")
    joint = Joint(Alphabet.native(Spellings(Tiles.load()), codec))

    def camera(value):
        return SimpleNamespace(
            folio=joint.alphabet.spelling.render(value.encode()) if isinstance(value, str) else value
        )

    return SimpleNamespace(joint=joint, camera=camera, model=SimpleNamespace())


def alien():
    raw = np.random.default_rng(1771).integers(0, 256, (18, 13, 4), dtype="uint8")
    raw[:3, :4, 3] = 0
    return Glyph.from_image(Image.fromarray(raw))


def test_interact(assistant):
    agent = assistant
    visual = agent.camera("山海\ufffc").folio
    wire = packet(agent.joint, visual)
    obj = alien()
    assert not wire["objects"]

    def edit(op, i, **kw):
        nonlocal wire
        new = alter(agent, dict(input={"eqg": wire["eqg"]}, op=op, index=i, **kw))
        wire = packet(agent.joint, new)
        return new

    edit("replace", 1, addition={"glyph": b64(png(obj.original()))})
    assert wire["text"] == "山\ufffc\ufffc" and wire["objects"] == ((1, 0),)
    edit("repeat", 1)
    assert wire["objects"] == ((1, 0), (2, 0)) and wire["unique"] == 1
    edit("swap", 2, second=3)
    assert wire["objects"] == ((1, 0), (3, 0))
    edit("insert", 4, addition={"text": "月牙"})
    last = edit("remove", 0)
    assert wire["text"] == "\ufffc\ufffc\ufffc月牙"
    assert last.cells[0].rgba == obj.rgba == last.cells[2].rgba
    app = Desk(agent, {}, books=False)
    got = []
    app.handle(dict(op="file", input=dict(eqg=wire["eqg"])), got.append)
    assert Folio.join(map(decode, got[0]["pages"])) == last.strip_labels()
    app.handle(dict(op="cell", index=2, input=dict(eqg=wire["eqg"])), got.append)
    assert got[-1]["sha"] == obj.digest
    assert decode(got[-1]["data"]) == png(obj.original())


@pytest.mark.parametrize("bad", [True, -1, 4, None, 1.5, "2"])
def test_bound(bad):
    with pytest.raises(ValueError):
        require_int(bad, 0, 3)
    assert require_int(len([1, 2]), 0, 3) == 2


def test_reject_forged_readings(assistant):
    for case in [
        dict(glyph=b64(png(alien().original())), answer="海"),
        dict(text="A", ids=[0]),
        dict(image="bad"),
    ]:
        with pytest.raises(ValueError):
            mark(assistant, case)


@dataclass
class Head:
    memory: Memory


def test_same_keys_different_values(assistant):
    src = assistant.camera("甲骨文").folio
    m = Memory(src, (2, 1), torch.tensor([[0.4, 0.6], [0.1, 0.9]]), order=(1, 2))
    new = Folio((src.cells[0], alien(), src.cells[2]))
    h = Head(m)
    updated = replace_column(h, new)
    with pytest.raises(ValueError):
        replace_column(h, new.take((0, 1)))
    assert torch.equal(m.raw, updated.memory.raw)
    signals = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    left = m.select(signals)
    right = updated.memory.select(signals)
    assert torch.equal(left.field, right.field) and left.indices == right.indices == (1,)
    assert left.visual.cells[0].digest != right.visual.cells[0].digest == new.cells[1].digest

    def reply():
        return dict(evidence=[dict(index=1, pixels=right.visual.cells[0].digest, box=[1, 1, 7, 7])])

    answer = SimpleNamespace(receipt=reply, page=SimpleNamespace(folio=src))
    rec = picture_trace(answer, new)
    assert rec["intervention"]["changed"] == [1]
    assert rec["evidence"][0]["origin"] == "edit" and rec["evidence"][0]["box"] is None
    with pytest.raises(RuntimeError):
        picture_trace(answer, src)


def test_http(assistant):
    desk = Desk(assistant, {"id": "dummy"}, books=False)
    wire = packet(assistant.joint, Folio((alien(),)))
    with Loopback(desk, 0) as service:
        worker = threading.Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:

            def post(headers=None, **over):
                request = {
                    "op": "cell",
                    "input": {"eqg": wire["eqg"]},
                    "index": 0,
                    "bundle": desk.signature,
                    **over,
                }
                c = HTTPConnection(*service.server_address, timeout=4)
                try:
                    c.request(
                        "POST",
                        "/api/glyph",
                        json.dumps(request),
                        {"Content-Type": "application/json", **(headers or {})},
                    )
                    r = c.getresponse()
                    return r.status, json.loads(r.read())
                finally:
                    c.close()

            assert post({"Host": "unrelated.example"})[0] == 403
            assert post({"Origin": "https://unrelated.example"})[0] == 403
            assert post({"Content-Type": "text/plain"})[0] == 415
            with desk.busy:
                assert post()[0] == 409
            assert post(bundle="stale")[1]["event"] == "error"
            assert post(index=False)[1]["event"] == "error"
            assert post()[1]["sha"] == alien().digest
        finally:
            service.shutdown()
            worker.join(timeout=4)
