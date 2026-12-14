import pytest
import numpy as np
import torch
from PIL import Image

from radial.stream_written_desk import Notebook
from radial import stream_mark_desk as desk
from radial.stream_selection_base import lexicon
from radial.stream_canvas_desk import data, raw, receive
from radial.stream_folio import png, Glyph
from radial.stream_ink_sheet import unpack
from radial.stream_exchange import loads
from radial.stream_sign_index import PictureIndex


def raw_ink():
    a = Image.new("RGBA", (35, 49), "white")
    a.paste("black", (7, 10, 19, 37))
    a.putpixel((0, 0), (45, 31, 119, 2))
    return a


def envelope(image=None, view="detail"):
    image = raw_ink() if image is None else image
    return dict(op="written", step="mark", png=data(png(image)), view=view)


class Eye:
    def see(self, x):
        v = torch.zeros(1, 128)
        v[0, 1] = 1
        return v, torch.tensor([[20.0, -10.0, -10.0, -10.0]])


def demo():
    return desk.Volume(
        Eye(),
        PictureIndex(np.eye(128)[:3], [1, 1, 1]),
        np.eye(128)[:3],
        "古林雨",
        lambda i: png(raw_ink().rotate(90, expand=True)),
        dict(image=None, letter=0.1),
    )


def test_local_image_and_transfer_do_not_require_either_predictor(monkeypatch):
    monkeypatch.setattr(desk, "VERIFIED", "")
    joint = lexicon()[1]
    w = Notebook(joint)
    r = w.request(envelope())
    assert not r["compare"] and not any(k in r for k in ("name", "letters"))
    assert (r["width"], r["height"]) == (35, 49)
    s = receive(r["page"]["frames"])
    assert unpack(raw(r["sheet"])) == s
    assert s.cells[0] == Glyph.from_image(raw_ink())
    frame = w.request(envelope(view="code"))
    assert joint.read(loads(raw(frame["eqg"]), joint)).cells == s
    assert "pen" not in vars(w) and "reader" not in vars(w) and not w.drawer._eye
    with pytest.raises(ValueError):
        w.request(envelope(view="reading"))


def test_anonymous_search_shares_no_names(monkeypatch):
    calls = []

    def load(*args, pictures_only=False):
        calls.append(pictures_only)
        r = demo()
        if pictures_only:
            r.head = None
            r.names = ()
        return r

    monkeypatch.setattr(desk.Volume, "load", load)
    w = Notebook(None)
    w.drawer.pin = "test"
    first = w.request(envelope(view="picture"))
    assert calls == [True] and w.drawer._eye.head is None
    assert "proposals" not in first and "name" not in first and first["ids"][0] == 1
    assert first["nearest"]["digest"] != first["source"] == first["returned"]
    letter = w.request(envelope(view="reading"))
    assert letter["name"] == "林" and "nearest" not in letter
    assert w.request(envelope(view="picture")) == first
    assert w.drawer._eye.head is None and w.drawer._named.head is not None
    assert w.drawer._eye.eye is w.drawer._named.eye
    assert calls == [True, False]
    w.drawer.close()


def test_rejects_hints_bad_shapes_and_speculative_identifiers():
    w = Notebook(None)
    for d in [dict(name="字"), dict(index=1), dict(probability=1), dict(view="label"), dict(png="")]:
        with pytest.raises(ValueError):
            w.request(envelope() | d)
    with pytest.raises(ValueError):
        w.request(envelope(Image.new("RGBA", (1, 11)), "picture"))
    with pytest.raises(ValueError):
        w.request(envelope(raw_ink().convert("RGB")))
