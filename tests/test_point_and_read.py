from itertools import product
import json

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol import quote_visually
from equisymbol.visual_dialogue import point_and_read as m
from research.point_and_read import render, train


def test_earliest_duplicate_title_can_prove_a_majority(monkeypatch):
    # Most likely point alone fails. Two disjoint addresses reach the same mark.
    p = np.zeros((256, 7))
    p[:, 0] = 1
    p[5, :2] = (0.13, 0.87)
    logits = np.zeros((256, 3))
    logits[:, 0] = -1000
    logits[:3, 0] = np.log([0.45, 0.32, 0.23])
    ids = tuple(str(i) for i in range(6))
    monkeypatch.setattr(
        m, "read_point", lambda _, a, x, y: dict(title="B" if x > 16 else "A")
    )
    seq, first = m.infer(None, None, ids, p, logits, probes=1)
    assert not first["title"] and seq.mass == pytest.approx(0.87)
    seq, second = m.infer(None, None, ids, p, logits)
    assert second["title"] == "A" and second["first"] is None
    assert second["lower"] == pytest.approx(0.64) and len(second["points"]) == 2


def test_no_renormalisation_on_truncation(monkeypatch):
    p = np.zeros((256, 7))
    p[:, 0] = 1
    p[3:5] = 0
    p[3, 1] = 1
    p[5, :2] = (0.12, 0.88)
    p[4, 0] = 1
    z = np.zeros((256, 3))
    z[0, 0] = 800
    monkeypatch.setattr(m, "read_point", lambda *_: dict(title="A"))
    seq, r = m.infer(None, None, range(6), p, z)
    assert seq.mass == pytest.approx(0.12)
    assert seq.left_out == pytest.approx(0.88)
    assert not r["title"] and r["lower"] < 0.5


def test_dependent_errors_and_exact_boundary():
    assert not m.certified(0.75, 0.75)
    assert not m.certified(0.72, 0.72) and 0.72 * 0.72 > 0.5
    assert m.certified(0.76, 0.75)
    for u, v in product(range(17), repeat=2):
        x, y = u / 16, v / 16
        edges = [a / 16 for a in range(17) if a <= min(u, v) and u + v - a <= 16]
        assert min(edges) == max(0, x + y - 1)
        assert all(z > 0.5 for z in edges) == m.certified(x, y)


def test_anonymous_colour_free_inverse():
    alphabet = quote_visually.names_for(["馬", "女", "字"])
    for frame in [
        "The subject is ○. Please show the seal and bronze pictures.",
        "这个字是○，写出它的甲骨文和篆书。",
    ]:
        for damage in [0, 2, 3]:
            title, im, box = render.printed(frame, "馬", bool(damage), 425)
            img, p = render.photograph(im, box, damage)
            strip = m.unroll(img)
            u, v = strip.target(*p)
            got = m.read_point(strip, alphabet, u, v)
            assert got["title"] == "馬"
            assert np.allclose(
                strip.focus(u, v),
                (p[0], p[1] + 32 + (p[0] - img.width // 2) * strip.shear),
            )
            data = np.asarray(im)
            assert (data[:, :, 0] == data[:, :, 1]).all()
    assert not m.unroll(Image.new("RGB", (256, 90), "white")).lines


def test_gradients_reach_both_outputs_and_image_encoder():
    torch.manual_seed(34)
    net = m.Net()
    x = torch.randint(0, 256, (3, 32, 2048), dtype=torch.uint8)
    f, p = net(x)
    y = train.batch_loss(f, torch.tensor([[2, 5, 1], [1, 0, 0], [0, 0, 0]]))
    loc = train.focus_loss(
        p, torch.tensor([[415.0, 16.0], [72.0, 15.0], [800.0, 17.0]])
    )
    enc = net.vision[0][0].weight
    for loss, head in [(y, net.project.weight), (loc, net.focus.weight)]:
        for grad in torch.autograd.grad(loss, (enc, head), retain_graph=True):
            assert grad.abs().max() > 0 and torch.isfinite(grad).all()
    f = net.code @ net.code.T
    assert torch.allclose(f, (7 * torch.eye(7) - 1) / 6, atol=1e-6)
    assert sum(p.numel() for p in net.parameters()) == 247430


def test_reader_authenticates_state(tmp_path):
    p = tmp_path / "reader.json"
    p.write_text(json.dumps({"format": "point-1", "state": "0" * 64}))
    (tmp_path / "reader.safetensors").write_bytes(b"fake")
    with pytest.raises(ValueError, match="Altered"):
        m.Reader.load(tmp_path)
    with pytest.raises(ValueError, match="Unexpected"):
        m.Reader.load(tmp_path, pin="0" * 64)
