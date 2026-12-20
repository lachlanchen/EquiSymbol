import itertools
from math import exp, log

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.visual_dialogue import visual_order as o
from equisymbol.visual_dialogue import volume as v, fovea
from research.illustrated_order import language as q


def test_law():
    u = torch.tensor([[[2.0, 2.0], [0.4, 4.0], [-1.3, 0.8]]], requires_grad=True)
    for rev in (False, True):
        weights = {}
        for n in range(4):
            for perm in itertools.permutations([1, 2, 3], n):
                trace = torch.tensor([perm + (0,) * (3 - n)])
                ll, _, _ = o.sequence_loss(u, trace, torch.tensor([rev]))
                weights[perm] = exp(-float(ll.detach()))
                ll.backward()
                assert torch.isfinite(u.grad).all()
                u.grad.zero_()
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        for key in weights:
            best = tuple(
                sorted(key, key=lambda i: [2.0, 4.0, 0.8][i - 1], reverse=not rev)
            )
            assert weights[best] >= weights[key]


def test_empty_mask_and_padding():
    x = torch.full((1, 3, 2), 0.0, requires_grad=True)
    cost, a, b = o.sequence_loss(
        x,
        torch.zeros((1, 3), dtype=torch.long),
        torch.tensor([True]),
        torch.tensor([[True, False, False]]),
    )
    assert (
        cost.item() == pytest.approx(log(2.0))
        and cost.item() == a.item()
        and b.item() == 0.0
    )
    cost.backward()
    assert x.grad.tolist() == [[[0.5, 0.0], [0.0, 0.0], [0.0, 0.0]]]


def table():
    rows = tuple(
        v.Slot(
            "x", s, o.Glyph.from_image(Image.new("RGB", (8, 9), (i * 70, 0, 3))), ({},)
        )
        for i, s in enumerate(("A", "B", "C"))
    )
    return v.Table("Z", rows)


def test_anonymous_feedback():
    t = table()
    x, b = t.render()
    r = o.labels(x, b)
    assert r.shape == (3, *o.ROW_SHAPE)
    assert r.max() > 0 and not o.labels(*t.render(labels=False)).any()
    assert np.array_equal(r[[1, 2, 0]], o.labels(*t.rotated().render()))
    meta = o.Sheet(
        ("", "", ""),
        tuple(row.ink.digest for row in t.rows),
        ((2.0, 0.0), (1.0, 3.0), (-2.0, 2.0)),
    )
    for rev, chosen, want in [
        (False, None, (2, 1)),
        (True, None, (1, 2)),
        (False, [3, 1, 3, 1], (3, 3, 1, 1)),
        (True, [], ()),
    ]:
        pack, cells = meta.emit(t, rev, chosen)
        assert cells == want and tuple(map(t.receive, pack.ink.cells)) == want
    with pytest.raises(ValueError):
        meta.emit(t.rotated(), True)
    with pytest.raises(ValueError):
        meta.order(False, (0,))
    with pytest.raises(ValueError):
        meta.order(False, (-1,))


def test_pointer_initialization():
    torch.manual_seed(0)
    first = fovea.PointNet().eval()
    second = o.Direction().eval()
    second.load_state_dict(first.state_dict(), strict=False)
    x = torch.rand(2, 1, 48, 128)
    size = torch.tensor([[210, 49], [252, 88]])
    with torch.inference_mode():
        z, c, k = second(x, size)
        a, b = first(x, size)
    assert torch.equal(z, a) and torch.equal(b, c) and k.shape == (2, 3)


def test_no_complete_template_overlap():
    import random

    rng = random.Random(31)
    for i in range(5000):
        text, pos, tag = q.positive("Ω", i % 2, i // 2 % 2, rng)
        assert text[pos] == "Ω"
        assert q.normalize(text.replace("Ω", "@")) not in q.RESERVED
        assert tag == i // 2 % 2 + 1
