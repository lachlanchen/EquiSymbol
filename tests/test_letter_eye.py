"""The score remains an exact categorical over legal letters plus blank."""

from itertools import product
from math import log

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from equisymbol.letter_parts import alphabet as a
from equisymbol.letter_parts import eye
from research.letter_parts import draw as d


def test_shared_start_and_rectangle():
    torch.manual_seed(4)
    f = eye.Frame("flat", 9)
    p = eye.Frame("parts", 9)
    x = torch.randn(2, 9)
    assert torch.equal(f(x), p(x))
    assert f(x)[0, 0].isclose(torch.tensor(log(2 * (a.COUNT - 1))))
    assert sum(v.numel() for v in f.parameters()) > sum(
        v.numel() for v in p.parameters()
    )
    torch.nn.init.normal_(p.linear.weight)
    v = p(x)
    assert v.size(-1) == a.COUNT
    assert torch.allclose(v.softmax(-1).sum(-1), torch.ones(2))
    u, um, o, om = [a.IDS[k] for k in "uüoö"]
    assert torch.allclose(v[:, um] - v[:, u], v[:, om] - v[:, o], atol=1e-6)
    assert torch.isfinite(v[:, um]).all()


def test_held_gradients_and_paths():
    torch.manual_seed(15)
    # Independently enumerate the paths consistent with a repeated glyph.
    h = torch.randn(4, 1, 7, dtype=torch.float64)
    frame = eye.Frame("parts", 7).double()
    with torch.no_grad():
        torch.nn.init.normal_(frame.linear.weight)
    targets = [a.IDS["ö"]] * 2
    probs = frame(h).log_softmax(-1)
    full = F.ctc_loss(probs, torch.tensor([targets]), [4], [2], reduction="sum")
    paths = [
        sum(probs[j, 0, k] for j, k in enumerate(path))
        for path in product((0, targets[0]), repeat=4)
        if [t[0] for t in eye.collapse(path)] == targets
    ]
    want = -torch.logsumexp(torch.stack(paths), 0)
    assert torch.allclose(full, want, atol=1e-12, rtol=0)
    x, y = [
        torch.autograd.grad(z, frame.linear.weight, retain_graph=True)[0]
        for z in (full, want)
    ]
    assert torch.allclose(x, y, atol=1e-12, rtol=0)
    u = a.IDS["ü"] - 1
    assert x[frame.marks[u]].abs().sum() > 0
    assert frame.marks[u] == frame.marks[targets[0] - 1]


def test_frame_indices():
    assert eye.collapse([0, 2, 2, 0, 2, 3, 0, 1, 1]) == [
        (2, 1, 3),
        (2, 4, 5),
        (3, 5, 6),
        (1, 7, 9),
    ]
    for bad in [[-1], [a.COUNT], [False], [2.0]]:
        with pytest.raises(ValueError):
            eye.collapse(bad)


def test_blind_draw(monkeypatch):
    tape = np.tile([a.IDS[c] for c in "Text seen in print and read "], 5).astype("<u2")
    starts = np.asarray([0, 1, 2], dtype="<i4")

    def trial(_):
        return ((k, tape, starts) for k, n in d.SCHEDULE)

    monkeypatch.setattr(d, "windows", trial)
    t1, m = d.plan(None, steps=4)
    t2, n = d.plan(None, steps=4)
    assert np.array_equal(t1, t2) and m == n
    assert not set(np.unique(t1[:, :, 1:])).intersection(d.EXCLUDED)
    assert all(m[k]["drawn"] == 4 * v for k, v in d.SCHEDULE)
    for j in range(4):
        for seq in t1[j, :48, 1:]:
            assert any(np.array_equal(tape[s : s + d.LENGTH], seq) for s in starts)


def test_identity_camera_body():
    models = []
    for name in eye.MODES:
        torch.manual_seed(88)
        models.append(eye.Eye(name).eval())
    strips = torch.randint(256, (2, 32, 120), dtype=torch.uint8)
    with torch.inference_mode():
        x, y = [m.stem(strips) for m in models]
        assert x.equal(y) and models[0](strips).equal(models[1](strips))
