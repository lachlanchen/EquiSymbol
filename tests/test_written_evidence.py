"""Alignment observers neither read the reference answer nor perturb decisions."""

from types import SimpleNamespace as NS

import pytest
import torch
from PIL import Image
from torch import nn

from equisymbol.visual_dialogue import written_evidence as we
from equisymbol.visual_dialogue import ink, prompt
from research.written_evidence import train


def test_directions_and_exclusion():
    h = torch.eye(4)[None]
    valid = torch.tensor([[True, True, True, False]])
    q = torch.tensor([[[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]]])
    both = we.Projection(4, 4)
    before = we.Projection(4, 4, paired=False)
    with torch.no_grad():
        both.key.weight.copy_(torch.eye(4))
        before.key.weight.copy_(torch.eye(4))
        both.query.weight.copy_(torch.cat([torch.zeros(4, 4), torch.eye(4)], 1))
        before.query.weight.copy_(torch.eye(4))
    assert both(q, h, valid).argmax(-1).tolist() == [[[1, 2]]]
    assert before(q, h, valid).argmax(-1).tolist() == [[[0, 1]]]
    assert both(q, h, valid).exp()[..., 3].eq(0).all()
    alt = q.clone()
    alt[:, :, -1] = 0
    assert torch.equal(before(q, h, valid), before(alt, h, valid))
    assert not torch.equal(both(q, h, valid), both(alt, h, valid))


def test_normalization_and_gradients():
    n = [2, 4, 3, 4]
    rows = [
        dict(
            student=dict(planes=[dict(n=4)]),
            y=[1] * k,
            locations=[[(i % 4, 1)]] * (k - 1),
        )
        for i, k in enumerate(n)
    ]
    lookup, labels = train.gather(rows, torch.tensor(n), 6)
    assert lookup.tolist() == [
        [[0, 1, 1, 1], [2, 3, 4, 5], [6, 7, 8, 8], [9, 10, 11, 12]]
    ]
    observed = labels[lookup[:, :, :-1]]
    assert observed.sum((-1, -2)).tolist() == [[1, 3, 2, 3]]
    net = we.Projection(8, 6)
    states = torch.randn(1, 4, 4, 8)
    valid = torch.arange(6)[None, :] < 4
    h = torch.randn(1, 6, 8)
    both = train.losses(net, states, h, valid, observed)
    total = (
        sum(
            train.losses(net, states[:, i : i + 1], h, valid, observed[:, i : i + 1])
            for i in range(4)
        )
        / 4
    )
    torch.testing.assert_close(total, both)
    both[:2].sum().backward()
    assert all(
        t.grad.isfinite().all() and t.grad.abs().sum() > 0 for t in net.parameters()
    )


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = NS(layers=[nn.Identity() for _ in range(28)])

    def forward(self, *, input_ids):
        x = input_ids[:, :, None].expand(-1, -1, 4).float()
        for module in self.language_model.layers:
            x = module(x)
        return x


def test_capture_replay_and_failure_cleanup():
    trunk = Body()
    ids = torch.tensor([[55] + [prompt.IMAGE_ID] * 4 + [57, 60]])
    clean = trunk(input_ids=ids)
    cell = trunk.language_model.layers[25]
    with we.Trace().listen(trunk) as trace:
        actual = trunk(input_ids=ids)
        frame = torch.ones(1, 1, 4)
        cell(frame)
        frame.fill_(3)
        cell(frame)
        frame.fill_(7)
    assert torch.equal(clean, actual)
    img = Image.new("RGB", (40, 40), "white")
    path = NS(
        weights=torch.ones(3, 4), size=img.size, grid=(2, 2), rgb=ink.visual_hash(img)
    )
    data = trace.collect(NS(trail=path, turn=NS(result=NS(prompt_positions=7))))
    assert data.steps[:, 0].tolist() == [60, 1, 3]
    assert torch.equal(data.page, clean[0, 1:5])
    proj = dict(test=we.Projection(4, 2))
    quote = data.match(proj, img, path)["test"]
    assert quote.box == (0, 0, 40, 40)
    assert we.States(data.page, data.steps[:1]).maps(proj) == dict(test=None)
    with pytest.raises(ValueError):
        data.match(proj, Image.new("RGB", (40, 40)), path)
    with pytest.raises(RuntimeError):
        with we.Trace().listen(trunk):
            raise RuntimeError("interrupted")
    assert not trunk._forward_pre_hooks and all(
        not layer._forward_pre_hooks for layer in trunk.language_model.layers
    )
