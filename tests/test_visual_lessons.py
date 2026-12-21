# ruff: noqa: F811
import copy
import functools

import pytest
import torch

from equisymbol.visual_dialogue import (
    ink_prediction as obj,
    lesson,
    network,
    prompt,
    shared_reader,
)
from test_ink_prediction import hierarchy
from test_shared_reader import loaded, page  # noqa: F401


@pytest.mark.parametrize("tree", [None, False, True])
def test_analytic_derivative_in_tiles(tree):
    torch.manual_seed(136)
    head = torch.nn.Linear(9, 13, bias=False, dtype=torch.float64).requires_grad_(False)
    pi = hierarchy(tree) if tree is not None else None
    x = torch.randn((23, 9), requires_grad=True, dtype=torch.float64)
    t = torch.randn_like(x)
    y = torch.randint(0, 7, (23,))

    def legal(z):
        return head(z)[:, [0, 1, 2, 3, 4, 5, 10]]

    expected = obj.conditional(legal(x), legal(t), y, pi).mean()
    truth = torch.autograd.grad(expected / 7, x)[0]
    for k in [1, 6, 32]:
        grad, metrics = lesson.derivative(
            head, x, t, y, pi, 1 / 7, pad=5, end=10, tile=k
        )
        torch.testing.assert_close(grad, truth, rtol=1e-12, atol=1e-14)
        assert abs((metrics[0] + metrics[1] - expected).item()) < 1e-12
        assert metrics[3] == 23


def test_shapes_and_rate():
    assert lesson.rate(1, 100, 1e-4) == pytest.approx(2e-5)
    assert lesson.rate(5, 100, 1e-4) == 1e-4
    assert lesson.rate(100, 100, 1e-4) == pytest.approx(1e-5)
    with pytest.raises(ValueError):
        lesson.rate(3, 2, 0.01)
    for x in [0, 3, 17]:
        with pytest.raises(ValueError):
            lesson.preceding(torch.ones((1, 3, 5)), x, 2)


def single_block(monkeypatch):
    for attr in ["encode", "complete"]:
        monkeypatch.setattr(
            network, attr, functools.partial(getattr(network, attr), blocks=1)
        )


def examples(loaded, page):
    reader = shared_reader.Reader(loaded.net, loaded.proc, loaded.about, eye=object())
    for bad in ("", "<|endoftext|>", "X" * 64):
        with pytest.raises(ValueError):
            lesson.make(reader, "When?", bad)
    with pytest.raises(ValueError):
        lesson.make(reader, "Find", "A", pictured=page, page=page, phrase=True)
    return (
        lesson.make(reader, "Color?", "Tan", page=page, phrase=True),
        lesson.make(reader, "Value?", "3", pictured=page),
    )


def plain_loss(net, delta, item, levels):
    def forward(view):
        args, n, _ = prompt.batch(
            net.model, [view], device="cpu", completion=[item.target], pad_to=8
        )
        state = network.full(net.model, args).last_hidden_state[
            0, n[0] - 1 : n[0] + len(item.target) - 1
        ]
        return net.lm_head(state)[
            :, list(range(prompt.PAD + 1)) + [prompt.END]
        ].double()

    t = forward(item.teacher)
    with delta.apply_to(net.model):
        p = forward(item.student)
    y = torch.tensor(list(item.target[:-1]) + [prompt.PAD + 1])
    return obj.conditional(p, t, y, levels).mean()


def test_actual_tiny_transformer_update_against_independent_loss(
    loaded, page, monkeypatch
):  # noqa: F811
    single_block(monkeypatch)
    net = loaded.net.eval().requires_grad_(False)
    trial = network.Update(net.model, blocks=1, rank=7)
    control = copy.deepcopy(trial)
    group = examples(loaded, page)
    tree = obj.Hierarchy.load(shuffle=False, device="cpu")
    records = []
    grads = []
    for p in trial.parameters():
        p.register_hook(lambda g: grads.append(g.clone()))
    stats = lesson.optimize(
        net,
        trial,
        torch.optim.SGD(trial.parameters(), lr=0.01),
        tree,
        iter(group),
        2,
        0.01,
    )
    assert len(grads) == 2 * len(list(trial.parameters()))
    p = torch.optim.SGD(control.parameters(), lr=0.01)
    for item in group:
        v = plain_loss(net, control, item, tree)
        records.append(v.item())
        (v / 2).backward()
    norm = torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0).item()
    p.step()
    assert norm > 0 and stats["norm"] == pytest.approx(norm, abs=5e-6)
    assert stats["actions"] == 6 and stats["answers"] == 2
    assert stats["nll"] + stats["distance"] == pytest.approx(sum(records) / 2, abs=1e-5)
    for got, want in zip(trial.parameters(), control.parameters(), strict=True):
        torch.testing.assert_close(got, want, atol=5e-8, rtol=2e-5)
    assert all(p.grad is None for p in net.parameters())
    assert not trial.in_use and not control.in_use
    with trial.apply_to(net.model), pytest.raises(ValueError):
        lesson.example(net, trial, tree, group[0], 1 / 2)
