"""No natural document, vocabulary table or model checkpoint is a fixture."""

from base64 import b64decode, b64encode
from types import SimpleNamespace as Ns
from threading import RLock

import pytest
import torch
from PIL import Image

from radial import stream_open_desk as page, stream_reading_desk as desk
from radial.stream_selection_base import lexicon
from radial.stream_intermediate import Bridge
from radial.stream_open_print import Observation
from radial.stream_scalar import RADIX, split, LENGTH
from radial.stream_folio import Folio, Glyph, png
from radial.stream_ink_sheet import unpack
from radial.stream_exchange import loads


class Blocks:
    def observe(self, batches):
        return [
            torch.tensor([c.rgba[0] % 16 for c in line.cells])
            .float()[:, None]
            .expand(-1, 384)
            .contiguous()
            for line in batches
        ]


class ToyDigits:
    def __call__(self, x, valid):
        n, m, _ = x.size()
        assert m <= LENGTH and n <= 16 and valid.shape == (n, m)
        selection = x[:, :, 0].long() % 3
        keys = torch.tensor([split(ord(c)) for c in "A\U0010ffff月"])[selection]
        logits = torch.cat(
            [torch.nn.functional.one_hot(keys[..., i], w) for i, w in enumerate(RADIX)], -1
        ).float()
        return logits * 10


def fixture(monkeypatch, add=True):
    joint = lexicon()[1]
    eye = Blocks()
    head = Ns(net=ToyDigits(), device="cpu")

    def picture(k):
        return Glyph.from_image(
            Image.new("RGBA", (8, 9), (k, 7, 9, 233)), method="ink", box=(8 * k, 0, 8 * (k + 1), 9)
        )

    raw = Folio(tuple(map(picture, range(3))))
    cap = Ns(folio=raw, view=Ns(orientation=Ns(turns=1), deskew=1.5))
    estimate = page.reproject(head, raw, eye.observe([raw])[0])
    bounds = ((0, 16, 9, 24), (0, 8, 9, 16), (0, 0, 9, 8))
    insert = Glyph.from_image(Image.new("RGBA", (9, 8), (12, 4, 8, 0)), box=bounds[1])
    art = Ns(
        raw=cap, boxes=bounds, surface=Folio((picture(1), insert, picture(1))), origins=(0, None, 2)
    )
    obs = Observation(
        Ns(layout=None), Image.new("RGB", (9, 24)), cap, estimate, bounds, art if add else None
    )
    monkeypatch.setattr(page, "setup", lambda *_: Ns(lens=head, observe=lambda b: obs))
    reader = desk.DeskReader(
        Bridge(joint, eye), None, "example", open_modes=dict(scalar=True, illustrated=True, union=False)
    )
    host = Ns(agent=Ns(guard=RLock(), joint=joint), outlines=None, interpretation=reader)

    def action(**kw):
        history = []
        body = dict(
            input=dict(image=b64encode(png(obs.photo)).decode()), read="illustrated" if add else "scalar"
        )
        desk.run(host, body | kw, history.append)
        return history[0]["details"]

    return raw, insert, joint, action


def test_upright_mark_and_hidden_colour(monkeypatch):
    original, picture, joint, call = fixture(monkeypatch)
    d = call()
    assert d["layout"]["characters"] == ["A", None, "月"]
    assert d["digits"] == 3 and b64decode(d["code"])[3:6] == bytes((255,) * 3)
    assert d["layout"]["camera_indices"] == [0, None, 2]
    assert d["capture"]["items"][0]["box"] == (0, 16, 9, 24) and d["plane"]["size"] == (9, 24)
    assert unpack(b64decode(d["raw"]["html"])).strip_labels() == original.strip_labels()
    raw = joint.read(loads(b64decode(d["raw"]["eqg"]), joint)).cells
    assert raw.strip_labels() == original.strip_labels()
    seq = joint.read(loads(b64decode(d["layout"]["eqg"]), joint)).cells
    assert seq.cells[1].rgba == picture.rgba
    assert unpack(b64decode(d["capture"]["html"])).cells[0].rgba == original.cells[0].rgba
    d2 = call(substitute={"at": 0, "from": 2})
    assert d2["assigned"] == ["月", None, "月"] and d2["changed"] == [0]
    assert d2["used"] != d["used"] and d["capture"] == d2["capture"]
    assert d2 == call(observation=d2["observation"])
    with pytest.raises(ValueError):
        call(substitute={"at": 1, "from": 2})
    with pytest.raises(ValueError):
        call(substitute={"at": -1, "from": 0})


def test_full_scalar_and_no_spelling(monkeypatch):
    raw, _, joint, call = fixture(monkeypatch, False)
    d = call()
    assert d["assigned"] == list("A\U0010ffff月")
    assert d["raw"] is None
    d2 = call(threshold=1, observation=d["observation"])
    assert d2["assigned"] == [None] * 3
    assert d2["capture"] == d["capture"]
    assert (
        joint.read(loads(b64decode(d2["layout"]["eqg"]), joint)).cells.strip_labels()
        == raw.strip_labels()
    )
    with pytest.raises(ValueError):
        call(threshold=True)
    with pytest.raises(ValueError):
        call(observation=d["observation"][:-8])
    with pytest.raises(ValueError):
        call(input={"text": "a string"})


def test_reprojection_multiple_batches():
    head = Ns(net=ToyDigits(), device="cpu")
    n = 16 * LENGTH + 1
    blank = Glyph.from_image(Image.new("RGBA", (1, 1)))
    r = page.reproject(
        head, Folio((blank,) * n), torch.arange(n).remainder(3).float()[:, None].expand(-1, 384)
    )
    assert r.text == ("A\U0010ffff月" * n)[:n]
