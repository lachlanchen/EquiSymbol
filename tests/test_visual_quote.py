"""Independent pixel and gradient checks for the visual response."""

import numpy as np
from PIL import Image
import pytest
import torch
from types import SimpleNamespace as Item

from research.visual_quote import fit
from equisymbol.visual_dialogue import visual_quote as v, reading, prompt


def test_window_budget_and_ties():
    for h, w in [(2, 2), (3, 11), (6, 9), (7, 19)]:
        a = np.ones((h, w))
        a /= a.sum()
        assert v.window(a)[0] == (0, 0, min(w, 7), min(h, 3))
        b = np.random.default_rng(211).random((h, w))
        b /= b.sum()
        (x, y, r, s), m = v.window(b)
        assert (
            0 <= x < r <= w
            and 0 <= y < s <= h
            and (s - y, r - x) == (min(h, 3), min(w, 7))
        )
        assert m == pytest.approx(
            max(b[i : i + 3, j : j + 7].sum() for i in range(h) for j in range(w))
        )
    for bad in (np.zeros((2, 3)), np.array([[2.0, -1.0]]), np.array([[np.nan]])):
        with pytest.raises(ValueError):
            v.window(bad)


def test_crop_is_not_transcribed(tmp_path):
    photo = Image.linear_gradient("L").crop((0, 0, 191, 103)).convert("RGB")
    a = np.zeros((4, 10))
    a[1:, 3:] = 1 / 21
    crop = v.Quote.make(photo, a)
    assert crop.box == (57, 25, 191, 103)
    dest = tmp_path / "picture"
    record = crop.save(dest)
    (cell,) = reading.opaque((dest / "answer.eqg").read_bytes()).cells
    assert (
        cell.original().convert("RGB").tobytes() == photo.crop(record["box"]).tobytes()
    )
    assert crop.glyphs.spelling() is None
    crop.page.putpixel((1, 1), (250, 100, 0))
    with pytest.raises(ValueError):
        _ = crop.glyphs


def test_padding_and_suffix_do_not_influence_locations():
    torch.manual_seed(713)
    samples = [
        Item(
            planes=[Item(length=k)],
            ids=tuple([71] + [prompt.IMAGE_ID] * k + [99, 55, 365]),
        )
        for k in (4, 13)
    ]
    x = torch.randn(2, 24, 32)
    head = v.Head(32, 8)
    hyp = head(*v.gather(x, samples)).exp()
    assert torch.all(hyp[0, 0, 4:] == 0)
    torch.testing.assert_close(hyp.sum(-1), torch.ones(2, 1))
    x[0, len(samples[0].ids) :] = 37
    x[1, len(samples[1].ids) :] = -521
    torch.testing.assert_close(hyp, head(*v.gather(x, samples)).exp(), atol=0, rtol=0)
    z = x.clone()
    z[0, 2] += 8
    assert not torch.allclose(hyp[0], head(*v.gather(z, samples)).exp()[0])


def test_moments_and_gradients():
    torch.manual_seed(5)
    h = torch.randn(3, 9, 20)
    q = torch.randn(3, 4, 20)
    valid = torch.tensor([[True] * n + [False] * (9 - n) for n in (4, 9, 5)])
    z = v.center(h, valid)
    torch.testing.assert_close(z.sum(1), torch.zeros_like(z[:, 0]), atol=2e-6, rtol=0)
    target = torch.rand(3, 4, 9) * valid[:, None, :]
    target /= target.sum(-1, keepdim=True)
    model = v.Head(20, 7)
    terms = fit.losses(model, q, z, valid, target)
    prob = model(q, z, valid).exp()
    values = torch.einsum("ijk,ikh->ijh", prob - target, z)
    torch.testing.assert_close(terms[1], values.square().mean())
    # The gradients are distinct. Their sum gives the joint gradient.
    a, b, combined = [
        torch.autograd.grad(obj, list(model.parameters()), retain_graph=True)
        for obj in (terms[0], terms[1], terms[0] + terms[1])
    ]
    for x, y, d in zip(a, b, combined):
        assert x.isfinite().all() and y.isfinite().all()
        assert not torch.allclose(x, y)
        torch.testing.assert_close(x + y, d)


def test_tied_representations_are_unidentifiable():
    mask = torch.ones((1, 4), dtype=torch.bool)
    z = torch.zeros((1, 4, 16))
    t = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    a, b, _ = fit.losses(v.Head(16, 8), torch.randn(1, 1, 16), z, mask, t)
    assert b.item() == 0.0 and a.item() == pytest.approx(np.log(4))


def test_full_schedule():
    design = fit.order(3472)
    assert design.shape == (3472, 8)
    assert fit.rate(len(design)) == pytest.approx(0.0001)
    for epoch in design.reshape(8, -1):
        np.testing.assert_array_equal(np.sort(epoch), np.arange(3472))
