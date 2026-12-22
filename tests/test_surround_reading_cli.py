"""A page can be reused and an output glyph can become the next page."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import pytest
from safetensors.torch import save
from equisymbol import read_surround as cli
from equisymbol.visual_dialogue import binding_eyes as v, surround_reading as m, reading
from radial.stream_folio import png
from radial.ilm.tokens import vocabulary
from research.surround_reading import product


class MockOptics:
    device = "cpu"
    calls = 0

    def inspect(self, photo):
        self.calls += 1
        w, h = photo.size
        boxes = np.array([[0, 0, w, h], [0, 0, max(1, w // 2), h]])
        conf = np.array([0.82, 0.76])
        return v.Sheet(
            photo.size,
            boxes,
            conf,
            v.geometry(photo, boxes, conf),
            np.zeros((2, v.VISUAL), np.float16),
            np.array([[10, 37], [11, 37]]),
        )

    def inquire(self, img):
        _, boxes, n = v.windows(img)
        return v.Inquiry(np.zeros((len(boxes), v.VISUAL), np.float16), boxes, n)


class MockField:
    training = False
    device = torch.device("cpu")
    calls = 0

    def __call__(self, pixel_values, return_dict):
        assert return_dict and pixel_values.shape == (1, 3, 448, 448)
        self.calls += 1
        y = torch.arange(1025 * m.D).view(1, 1025, m.D).float()
        return SimpleNamespace(last_hidden_state=y.sin())


def reader():
    torch.manual_seed(454)
    weights = save(m.Reader().state_dict())
    pin = sha256(weights).hexdigest()
    with pytest.raises(ValueError):
        cli.restore(weights[:-2], pin)
    return cli.Reader(
        MockOptics(), cli.restore(weights, pin), MockField(), dict(selector=pin)
    )


def test_separate_acquisition_and_reuse(tmp_path):
    torch.set_num_threads(1)
    model = reader()
    photo = Image.new("RGB", (43, 23), "white")
    photo.paste("blue", (0, 0, 9, 23))
    original = photo.copy()
    opened = model.open(photo)
    photo.paste("orange", (0, 0, 43, 23))
    a = opened.ask("Which word?", explain=True)
    b = opened.ask("Which word?")
    assert model.optics.calls == model.view.calls == 1
    assert a.index == b.index == np.argmax(a.details["scores"]) and a.stop == "end"
    assert a.glyphs.payload == b.glyphs.payload
    assert 0 <= a.details["rotated_index"] <= 1
    rep = a.save(tmp_path / "ans")
    assert product.original(tmp_path / "ans", original) == rep
    c = model.ask("Now?", page=a.glyphs)
    assert c.details["size"] == [a.box[2], a.box[3]]
    with pytest.raises(ValueError):
        opened.ask(Image.new("RGB", (45, 14), "white"))


def test_inputs(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    model = reader()
    monkeypatch.setattr(cli.Reader, "load", lambda *a, **kw: model)
    photo = Image.new("RGB", (73, 21), "red")
    path = tmp_path / "source.png"
    path.write_bytes(png(photo))
    q = "What is this?"
    sources = {"text": q}
    printq = reading.take(q)
    for mode, data in {
        "image": png(printq.picture()),
        "tokens": json.dumps(vocabulary().encode(q)).encode(),
        "glyphs": printq.assets()["glyphs.eqg"],
    }.items():
        p = tmp_path / (mode + "-in")
        p.write_bytes(data)
        sources[mode] = str(p)
    got = []
    for kind, text in sources.items():
        folder = tmp_path / kind
        cli.main(["--" + kind, text, "--page", str(path), "--out", str(folder)])
        got.append(product.original(folder, photo))
    assert got[1:] == [got[0]] * 3
    cli.main(
        [
            "--text",
            "Word?",
            "--page-glyph",
            str(tmp_path / "text" / "answer.eqg"),
            "--out",
            str(tmp_path / "loop"),
        ]
    )
    assert (tmp_path / "loop" / "reply.json").exists()


def test_release_without_theory_success():
    g = dict(local=True, law=False, first_local=True, ahead=True, size=True)
    a = {"initial": {"pixels": 318}, "repeated": {"pixels": 318}}
    assert product.qualified(g, a, {"image": True}, True) == dict(
        replay=True, optional=True, law=False
    )
    assert not product.qualified(g, a, {"image": True}, False)["optional"]
    a["initial"]["pixels"] = 317
    assert not product.qualified(g, a, {"image": True}, True)["optional"]
