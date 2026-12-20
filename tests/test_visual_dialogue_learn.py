"""Check true positions, legal choices, cache parity and signed supervision."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from equisymbol.visual_dialogue import prompt as p
from research.visual_dialogue import learn, blocks, features, device
from test_visual_trace import tiny


def rows(size=16):
    return [
        dict(
            pair=i // 2,
            row=i,
            student={"ids": [10, i + 1, 31, 77][: 2 + i % 3]},
            teacher={"ids": [10, 5, i + 1]},
            y=[i % 70 + 1] * (1 + i % 3) + [p.END],
        )
        for i in range(size)
    ]


def sample():
    return SimpleNamespace(
        turns=rows(), prompt=lambda item: p.Prompt(tuple(item["ids"]), ())
    )


def test_plan():
    data = rows(64)
    order = learn.plan(data, limit=32)
    summary = learn.summary(data, order)
    assert order == learn.plan(data, limit=32)
    assert summary["steps"] == 4 and summary["blocks"] == 16
    for step in order:
        assert sum(map(len, step)) == 16
        for group in step:
            assert all(
                i % 2 == 0 and i + 1 == j
                for i, j in zip(group[::2], group[1::2], strict=True)
            )
    assert learn.rate(96) == pytest.approx(0.000075)
    assert learn.rate(2048) == pytest.approx(0.0000075)
    data[2]["row"] = 5
    with pytest.raises(ValueError):
        learn.plan(data)


def test_physical_cost_against_logits():
    trunk = tiny()
    z = torch.randn(2, 7, 64, requires_grad=True)
    t = torch.randn(2, 64, requires_grad=True)
    labels = [[4, p.END], [6, 66, 77, p.END]]
    starts = [5, 2]
    values = learn.costs(trunk, z, starts, labels, t)
    total = 0.0
    for i, targets in enumerate(labels):
        single = []
        for j, k in enumerate(targets):
            logits = trunk.language_model.embed_tokens.weight @ z[i, starts[i] - 1 + j]
            legal = torch.cat([logits[: p.PAD], logits[[p.PAD, p.END]]])
            single.append(legal.logsumexp(0) - logits[k])
        total = total + sum(single) / len(single)
    torch.testing.assert_close(values[0], total)
    learn.step_loss(values, "predict").backward()
    assert t.grad is None
    assert (
        torch.count_nonzero(z.grad[0, :4]) == 0
        and torch.count_nonzero(z.grad[0, 6:]) == 0
    )
    assert torch.count_nonzero(z.grad[1, 1:5]) > 0
    with pytest.raises(ValueError):
        learn.costs(trunk, z, starts, [[p.PAD, p.END], labels[1]], t)


def test_signed_difference():
    h = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    assert not learn.difference(h, h)[0].any()
    opposite = learn.difference(h, h[[1, 0, 3, 2]])[0]
    assert opposite[0] == pytest.approx(8.0 / 2.04) and opposite[1] == 0
    assert not learn.difference(5 * h, h)[0].any()
    assert learn.difference(h, h)[1][1] == 0
    with pytest.raises(ValueError):
        learn.difference(h[:3], h[:3])


def test_frozen_archives_and_steps(tmp_path):
    cache = sample()
    data = cache.turns
    steps = learn.plan(data, limit=32)
    trunk = tiny().to(torch.bfloat16)
    delta, op = learn.initialization(trunk, blocks=1, rank=4)
    digest = learn.digest(delta.state_dict())
    payload = {}
    for j, indices in enumerate(steps[0]):
        frozen = learn.freeze(trunk, cache, indices, blocks=1)
        assert not frozen[0].requires_grad and not frozen[2].requires_grad
        features.equivalence(trunk, delta, cache, indices, frozen, depth=1)
        blocks.add(payload, 0, j, indices, frozen)
    dest = tmp_path / blocks.file(0)
    rec = blocks.export(dest, payload, 0, steps)
    trained = []
    for arm in ["answers", "predict"]:
        net, op = learn.initialization(trunk, blocks=1, rank=4)
        assert learn.digest(net.state_dict()) == digest
        with blocks.reader(dest, rec, 0, steps) as fd:
            fake = deepcopy(data)
            fake[0]["y"][0] += 1
            j = next(j for j, g in enumerate(steps[0]) if 0 in g)
            with pytest.raises(ValueError):
                blocks.fetch(fd, fake, 0, j, steps[0][j], "cpu", 64)
            stream = (
                blocks.fetch(fd, data, 0, k, g, "cpu", 64)
                for k, g in enumerate(steps[0])
            )
            result = learn.update(trunk, net, op, stream, arm, 1, blocks=1)
        assert result["norm"] > 0 and all(p.grad is None for p in trunk.parameters())
        trained.append(learn.digest(net.state_dict()))
    assert len({*trained, digest}) == 3
    with pytest.raises(ValueError), blocks.reader(dest, rec, 1, steps):
        pass
    dest.write_bytes(dest.read_bytes()[:-1] + b"\x80")
    with pytest.raises(ValueError), blocks.reader(dest, rec, 0, steps):
        pass


def test_cost():
    a = dict(boards=[dict(uuid="a", millijoules=203)])
    b = dict(boards=[dict(uuid="a", millijoules=1203)])
    assert device.difference(a, b) == 1.0 and device.difference(a, {}) is None
    with pytest.raises(ValueError):
        device.difference(b, a)
