"""Genuine rectangle transport and independent synthetic control checks."""

from __future__ import annotations
import json
from hashlib import sha256

from PIL import Image
from safetensors.torch import save_file
import numpy as np
import pytest
import torch

from radial.stream_selection_base import Core, Selector, lexicon
from radial.stream_visual_answer import Reader, export, Optical
from radial.stream_folio import Folio, Glyph
from radial.stream_exchange import dumps
from radial.stream_selection_input import Palette, as_query, spelling, intervals
from radial.stream_visual_selection import pack
from research import train_stream_visual_selection as train


def optic():
    torch.manual_seed(849102)
    return Core(Selector("optical").eval()), lexicon()


def test_no_lookup_and_output(tmp_path):
    model, (codec, joint) = optic()
    glyph = Glyph.from_image(Image.new("RGBA", (27, 44), (33, 4, 50, 92)), text="鸡", suggested="鸭")
    document = Folio((glyph,))
    user = Reader(model, codec, joint)
    raw = Optical()
    q = joint.alphabet.spelling.render(b"Letter?")
    source = raw.query(q, document)
    assert source.words.tolist() == [0] and not source.visual[:, 1:].any()
    x = user.select("Letter?", document)
    y = user.select(dumps(joint.encode(q)), dumps(joint.encode(document)))
    assert x.packet == y.packet and x.edges == y.edges
    assert x.visual.cells[0].rgba == glyph.rgba and x.projection == "\ufffc"
    assert x.score == 1.0 and x.left == 0
    export(x, tmp_path)
    assert Folio.read((tmp_path / "answer.png").read_bytes()).fingerprint == x.visual.fingerprint
    assert json.loads((tmp_path / "details.json").read_bytes()) == x.receipt()
    with pytest.raises(ValueError):
        user.select("?", Folio(()))
    assert user.select(document).visual.cells[0].text is None


def test_serving_matches_training_shape():
    model, (codec, joint) = optic()
    typed = joint.alphabet.spelling.render
    ink = Glyph.from_image(Image.new("RGB", (92, 115), "black"))
    q = Folio((ink,) + typed("中A？".encode()).cells)
    page = Folio((ink, ink) + typed("aabbcc".encode()).cells)
    table = Palette(joint)
    v = as_query(spelling(codec), table, table.encode(q), table.encode(page))
    gold = intervals([1, 1, 2], [1, 1], len(q))
    w = pack([v], [gold])
    logits = model(w, torch.from_numpy(table.table()))
    x = Reader(model, codec, joint).select(q, page)
    assert (x.left + len(q)) * 96 + len(x.visual) - 1 == int(logits.argmax())
    assert x.score == float(logits.softmax(-1).max().detach())


def test_exact_seal(tmp_path):
    layer = Selector("optical")
    filename = tmp_path / "reader.safetensors"
    save_file(layer.state_dict(), str(filename))

    def h(p):
        return sha256(p.read_bytes()).hexdigest()

    doc = tmp_path / "evidence/stream-v1/visual-selection/fit-optical.json"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        json.dumps(
            dict(
                arm="optical",
                file=filename.name,
                weights=h(filename),
                version="visual-interval/1",
                trainable=sum(p.numel() for p in layer.parameters()),
            )
        )
    )
    net, _ = Core.load("optical", h(doc), root=tmp_path)
    assert net.net is None and all(not p.requires_grad for p in net.layer.parameters())
    with pytest.raises(ValueError):
        Core.load("optical", "1" * 64, root=tmp_path)
    filename.write_bytes(b"not used")
    with pytest.raises(ValueError):
        Core.load("optical", h(doc), root=tmp_path)


def test_batch_law():
    from types import SimpleNamespace
    from research.prepare_stream_visual_selection import DT

    # Include a title, a left padding discrepancy, and multiple true intervals.
    x = SimpleNamespace(
        idx=np.zeros(2, dtype=DT),
        frames=np.ones((45, 3), dtype="<u2"),
        words=np.arange(32, dtype="<u2"),
        gold=np.array([6, 98, 192], dtype="<u4"),
    )
    x.idx[0] = (0, 0, 0, 2, 29, 29, 26, 2, 0, 2, 0, 0)
    x.idx[1] = (29, 26, 2, 0, 2, 16, 6, 1, 0, 0, 1, 1)
    b = train.batch(x, np.array([1, 0]))
    assert b.sizes.tolist() == [[2, 16], [29, 29]] and b.qpad == 2
    assert b.gold.tolist() == [[192, -1], [6, 98]]
    assert not b.words[0, 6:].any() and not b.view[0, 16:].any()
    assert b.words[0, 0] == 26 and b.words[1, 25] == 25
    assert train.rate(50, 1000) == 0.0005 and train.rate(1000, 1000) == pytest.approx(0.00005, abs=1e-15)
