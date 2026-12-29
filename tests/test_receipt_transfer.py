"""Partial annotations, visible code extension and actual page address replay."""

from itertools import product
import numpy as np
import torch
import pytest
from PIL import Image

from equisymbol.visual_dialogue import receipt_transfer as api, reading
from research.receipt_transfer import targets, partial, reserve


def test_preserve_prior_odds():
    old = api.m.simplex(15)
    new = api.m.simplex(19)
    fix = torch.Generator().manual_seed(73)
    w = torch.randn(14, 192, 1, generator=fix)
    b = torch.randn(14, generator=fix)
    large, extra = api.lift(w, b, old, new)
    x = torch.randn(127, 192, generator=fix)
    a = (x @ w[:, :, 0].T + b) @ old
    t = torch.cat([a, torch.full((len(x), 4), api.PREFIX)], 1)
    y = (x @ large[:, :, 0].T + extra) @ new
    torch.testing.assert_close(t - t[:, :1], y - y[:, :1], rtol=3e-5, atol=4e-5)
    with pytest.raises(ValueError):
        api.lift(w, b, old, old)


def test_marginal_pullback():
    z = torch.tensor(
        [[[1.0, 0.0, -2.0], [0.2, 0.4, -1.0]]], dtype=torch.float64, requires_grad=True
    )
    for test in product([False, True], repeat=6):
        mask = torch.tensor(test).reshape(z.shape)
        n = partial.partial_nll(z, mask)
        real = mask.any(-1)
        p = z.detach().softmax(-1)
        m = p * mask
        count = max(int(real.sum()), 1)
        total = -(m.sum(-1)[real].log()).sum() / count
        assert n.item() == pytest.approx(total.item(), abs=1e-14)
        (g,) = torch.autograd.grad(n, z)
        pred = (
            p * real[:, :, None] - m / m.sum(-1, keepdim=True).clamp_min(1e-20)
        ) / count
        torch.testing.assert_close(g, pred, atol=3e-16, rtol=1e-14)
        assert torch.isfinite(g).all()


def test_weak_locations():
    g = torch.tensor([[[0.4, 0.1, 0.3, 0.1, 0.0], [0.4, 0.7, 0.2, 0.1, 0.0]]] * 3)
    p = torch.cat([g[:, [1, 0]], torch.zeros(3, 22, 5)], 1)
    labels = torch.zeros(3, 2, dtype=torch.long)
    labels[0, 0] = 1
    alts, loc, base = partial.support(
        g, labels, p, [{}, dict(answers=[0, 1]), dict(answers=[])], 1
    )
    for v in alts.values():
        assert torch.equal(v[0], alts["set"][0]) and v[0, 0, 2] and not v[2].any()
    i = partial.TOTAL
    assert alts["set"][1].sum() == 2 and alts["set"][1, i, 1:3].all()
    assert alts["first"][1].sum() == 1 and alts["first"][1, i, 2]
    assert alts["empty"][1].sum() == 6 and base.tolist() == [True, False, False]
    assert loc[0, :2].tolist() == [0, 1]


def test_labeled_amounts():
    item = dict(
        words=["RM", "10.00", "RM 10.00", "1234567890123456", "2,234.50"],
        bboxes=[
            (10, 8, 18, 12),
            (19, 8, 29, 12),
            (33, 120, 55, 134),
            (11, 20, 38, 26),
            (18, 92, 35, 101),
        ],
        entities=dict(total="RM 10.00"),
    )
    obs = targets.view(item, 100, 200)
    assert obs["answers"] == [1, 3]
    assert obs["exact_box"] == [33, 120, 55, 134]
    assert not targets.combine([0, 0, 5, 7], [6, 5, 10, 9])
    assert not targets.view(dict(item, entities=dict(total="$2.20")), 100, 200)[
        "answers"
    ]
    assert reserve.groups("  æ π ２.Co") == reserve.groups("Æ,π2 co")
    rows = [dict(vendor=str(k)) for k in (0, 0, 1, 2, 2, 2, 3, 4)]
    result = reserve.choose(rows, "0")
    assert result["report"]["planes"] == 4 and rows[0]["subset"] == "learn"


def test_source_and_ink():
    machine = api.Printer()
    page = Image.new("RGB", (160, 90), "red")
    z = np.zeros((5, 25), np.float32)
    z[:, 0] = 1
    z[2, 2] = 3
    rows = np.zeros((24, 44), np.float32)
    rows[:, :4] = [0.25, 0, 0.75, 0.5]
    answer = "RM 77.00"
    rows[1, 4 : 4 + 2 * len(answer) : 2] = [api.ALPHABET.index(k) + 1 for k in answer]
    data = np.r_[z.ravel(), rows.ravel()]
    form = machine.form(page, data)
    assert form.fields[2]["value"] == answer and form.fields[3]["status"] == "absent"
    blob = form.packets[form.fields[2]["witness"]]
    glyph = reading.opaque(blob).cells[0].original().convert("RGB")
    assert (
        glyph.size == (80, 45) and glyph.tobytes() == page.crop(form.boxes[1]).tobytes()
    )
    broken = data.copy()
    broken[-1] = 200
    with pytest.raises(ValueError):
        machine.form(page, broken)
