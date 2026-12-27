"""Exercise the actual attention blocks, repeated candidates, controls and renderer."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from equisymbol.branches import forms, network, optics
from equisymbol.ink_span.context import Reader


def module():
    torch.manual_seed(155)
    net = Reader(7, depth=2).eval()
    net.marker.normal_()
    return net


def test_private_and_shared_parameter_gradients():
    # Ragged pages, unequal option lengths and distinct numbers of options.
    reader = module()
    private = deepcopy(reader)
    inputs = [(15, 6, 2, 5, 3), (5, 2, 2, 4)]
    x = torch.randn(sum(map(sum, inputs)), 768, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a = network.plan(inputs, "shared")
    b = network.plan(inputs, "repeat")
    assert a.work < b.work
    s, r = network.score(reader, x, a), network.score(private, y, b)
    assert s[1, 2] == -torch.inf
    torch.testing.assert_close(s, r, rtol=1e-5, atol=2e-6)
    for v in (s, r):
        torch.nn.functional.cross_entropy(v, torch.tensor([2, 0])).backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-4, atol=2e-6)
    for p, q in zip(reader.parameters(), private.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=2e-6)


@torch.inference_mode()
def test_order_insertion_omission_and_full():
    net = module()
    fields = [torch.randn(n, 768) for n in [10, 3, 2, 5, 6, 1]]

    def scores(order, mode="shared", hide="none"):
        z = [fields[i] for i in order]
        return network.score(
            net, torch.cat(z), network.plan([list(map(len, z))], mode), hide
        )[0]

    ref = scores([0, 1, 2, 3, 4])
    torch.testing.assert_close(scores([0, 1, 4, 5, 3, 2])[[3, 2, 0]], ref)
    torch.testing.assert_close(scores([0, 1, 3, 2]), ref[[1, 0]])
    assert not torch.allclose(ref, scores([0, 1, 2, 3, 4], "full"), atol=1e-5)
    for hide in ("both", "question", "passage"):
        a = scores(range(6), hide=hide)
        torch.testing.assert_close(a, scores(range(6), "repeat", hide))
        k = int(hide == "question")
        fields[k] = torch.randn_like(fields[k])
        torch.testing.assert_close(scores(range(6), hide=hide), a)


def test_topology():
    # The first shared positions can never depend on the last choice.
    packed = network.plan([[1, 1, 1, 2]])
    x = torch.from_numpy(packed.rows)
    mask = network.permitted(x[:, :, 3], x[:, :, 4] >= 0, False)[0, 0]
    assert mask[:5, :5].all() and not mask[:5, 5:].any()
    assert mask[5:8, :8].all() and not mask[5:8, 8:].any()
    assert mask[8:, :5].all() and mask[8:, 8:].all() and not mask[8:, 5:8].any()
    assert x[0, 5, 1] == x[0, 8, 1] == 5
    for ns in ([[1, 1, 1]], [[1, 0, 1, 1]], [[505, 1, 1, 1]]):
        with pytest.raises(ValueError):
            network.plan(ns)


@torch.inference_mode()
def test_two_physical_pages(monkeypatch):
    from equisymbol.ink_span import camera

    values = [
        "春天的早晨。一只小鸟飞到窗边。" * 4,
        "什么时候？",
        "早晨",
        "傍晚",
        "中午",
    ]
    for face in (0, 1):
        page, ranges = forms.print_page(values, face)
        assert list(optics.fields(page)) == ranges
        boxes = [(0, y, 128, y + 32) for a, b in ranges for y in range(a, b, 32)]
        monkeypatch.setattr(
            camera, "geometry", lambda *_: (boxes, torch.ones(len(boxes), 96))
        )
        got = optics.read_scan(SimpleNamespace(), page)
        assert got.widths[0] > 1 and got.widths[1:] == (1, 1, 1, 1)
        assert got.cells[-1] == (boxes[-1],)
        one = optics.boxes_image(page, got.cells[-1])
        pixels = np.array(page.crop(boxes[-1]).convert("RGBA"))
        assert np.array_equal(one.cells[0].pixels(), pixels)
        with pytest.raises(optics.Unreadable):
            optics.read_scan(None, Image.new("L", page.size, 255))
