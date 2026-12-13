"""HTTP desk operation on a mock word locator with authentic EquiSymbol packets."""

import base64
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest
from radial.stream_desk import Desk, b64
from radial.stream_dictionary_desk import request
from radial.stream_dictionary import Page, ink_query
from radial.stream_entry_pixels import upright, typeset
from radial.stream_entry_vision import Proposal
from radial.stream_exchange import dumps, loads
from radial.stream_sign_readings import native
from radial.stream_folio import png


class Fixed:
    def __init__(self, accept):
        self.accept = accept

    def index(self, src):
        p = Proposal(0.97, (0.1, 0.2, 0.27, 0.28), (0.32, 0.2, 0.96, 0.28))
        return Page(upright(src), (p,), None)

    def ask(self, idx, query):
        assert np.max(ink_query(query)) > 0
        return idx.respond([0.9 if self.accept else -0.5], 0.5)


@pytest.fixture(scope="module")
def context():
    p = Image.new("L", (800, 1000), 255)
    d = ImageDraw.Draw(p)
    d.text((96, 217), "stream", fill=0)
    d.text((263, 214), "A flowing body of water.", fill=23)
    return SimpleNamespace(agent=SimpleNamespace(joint=native()), dictionary=Fixed(True)), p


def sources(ctx):
    joint = ctx.agent.joint
    return [
        dict(text="stream"),
        dict(image=b64(png(typeset("stream")))),
        dict(eqg=b64(dumps(joint.encode(typeset("stream", separated=True))))),
    ]


def test_actual_round_trip(context):
    desk, page = context
    for query in sources(desk):
        replies = []
        Desk.handle(
            desk,
            dict(op="dictionary", bundle="attested", page=b64(png(page)), query=query),
            replies.append,
        )
        (v,) = replies
        assert v["event"] == "entry"
        record = v["record"]
        assert record["source"] == sha256(png(page)).hexdigest()
        pixels = Image.open(BytesIO(base64.b64decode(v["image"])))
        assert pixels.tobytes() == page.convert("RGBA").crop((256, 200, 768, 280)).tobytes()
        replay = desk.agent.joint.read(loads(base64.b64decode(v["eqg"]), desk.agent.joint)).cells
        assert record["visual"] == replay.fingerprint
        assert record["png"] == sha256(base64.b64decode(v["image"])).hexdigest()
        assert record["eqg"] == sha256(base64.b64decode(v["eqg"])).hexdigest()


def test_abstain_and_unavailable(context):
    desk, page = context
    raw = dict(op="dictionary", query={"text": "different"}, page=b64(png(page)))
    r = request(SimpleNamespace(dictionary=Fixed(False)), raw)
    assert r["record"]["status"] == "unconfirmed" and not {"eqg", "image", "heading"} & r.keys()
    with pytest.raises(ValueError):
        request(SimpleNamespace(dictionary=None), raw)
    for bad in [
        dict(query={}),
        dict(query={"text": "yes", "extra": ""}),
        dict(target=1),
        dict(x=42),
        dict(query={"entry": "x"}),
    ]:
        with pytest.raises(ValueError):
            request(desk, {**raw, **bad})
