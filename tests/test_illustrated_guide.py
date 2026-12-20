import numpy as np
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from equisymbol.visual_dialogue import illustration as page, reattach as v, prompt
from research.illustrated_guide import learn


def case():
    return page.Layout(20, 20, ((0, 0, 20, 10), (0, 10, 20, 20)))


def test_two_rows_and_padding():
    ids = [
        9,
        prompt.IMAGE_ID,
        prompt.IMAGE_ID,
        prompt.IMAGE_ID,
        prompt.IMAGE_ID,
        10,
        prompt.IMAGE_ID,
        7,
    ]
    original = v.area(ids, (1, 4, 4), case(), 10, True)
    shifted = v.area(ids, (1, 4, 4), case(), 10, True, shift=True)
    swapped = v.area(ids, (1, 4, 4), case(), 10, True, swap=(0, 1))
    assert np.array_equal(original[0], [0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0])
    assert np.array_equal(original[1], [0, 0, 0, 0, 0, 0.5, 0.5, 0, 0, 0])
    assert np.array_equal(original[[1, 0]], shifted[:2])
    assert np.array_equal(shifted, swapped)
    with pytest.raises(ValueError):
        v.area(ids, (1, 4, 6), case(), 10, True)


def test_visible_information_return():
    ports = SimpleNamespace(pictures=tuple(range(11, 20)))
    trunk = SimpleNamespace(language_model=SimpleNamespace(layers=[nn.Identity()]))
    block = trunk.language_model.layers[0]
    w = np.zeros((9, 5), np.float32)
    w[0, :2] = 0.5
    w[1, 2] = 1
    x = torch.tensor([[[2.0, 0.0], [4.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]]])
    with v.Memory(ports, [w], "cpu").attach(trunk) as mem:
        mem.ids = torch.tensor([[3, 3, 3, 12, 11]])
        y = block(x)
        assert torch.equal(x[:, :3], y[:, :3])
        assert torch.equal(y[:, 3:], torch.tensor([[[2.0, 1.0], [1.0, 2.0]]]))
        mem.ids = torch.tensor([[12]])
        assert torch.equal(block(x[:, 3:4]), y[:, 3:4])
        mem.ids = torch.tensor([[19]])
        assert torch.equal(block(x[:, 3:4]), x[:, 3:4])
        mem.ids = torch.tensor([[14, 12]])
        with pytest.raises(ValueError):
            block(x[:, 3:4])
    assert (
        torch.equal(block(x), x) and not block._forward_pre_hooks and mem.units is None
    )


def test_no_answer_leak():
    ports = SimpleNamespace(pictures=tuple(range(11, 20)))
    trunk = SimpleNamespace(language_model=SimpleNamespace(layers=[nn.Identity()]))
    block = trunk.language_model.layers[0]
    first = torch.tensor([[1, 2, prompt.IMAGE_ID, prompt.IMAGE_ID, 4, 12, 11]])
    row = dict(
        ids=first[0, :5].tolist(), planes=[dict(grid=(1, 4, 2))], layout=vars(case())
    )
    x = torch.randn(1, 7, 3)
    y = x.clone()
    y[:, 6:] += 100.0
    for arm in v.ARMS:
        with v.training(trunk, ports, [row], first, arm):
            a = block(x)
        with v.training(trunk, ports, [row], first, arm):
            b = block(y)
        assert torch.equal(a[:, :6], b[:, :6])
        assert torch.equal(a[:, :5], x[:, :5])
        assert (arm == "address") == torch.equal(a, x)


def test_mask_supplied_only():
    one = dict(task="intervention", supplied=True, count=2, photos=1, y=[11, 14, 2])
    other = dict(task="specific", supplied=False, count=2, photos=1, y=[11, 14, 2])
    r, t = learn.supervised(SimpleNamespace(pictures=(11, 12)), [one, other], [61, 74])
    assert (
        t == [62, 74] and r[0]["y"] == [14, 2] and r[1] == other and one["y"][0] == 11
    )
    with pytest.raises(ValueError):
        learn.supervised(
            SimpleNamespace(pictures=(11, 12)), [dict(one, y=[13, 2])], [12]
        )
