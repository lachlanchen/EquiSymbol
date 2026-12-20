from contextlib import nullcontext
import math
import torch
from torch import nn
import pytest

from research.paired_fields import learning as m


def test_detached_teacher_and_blind_bound():
    gen = torch.Generator().manual_seed(88)
    for i in range(50):
        x = torch.randn(4, 11, generator=gen, dtype=torch.float64)
        blind = torch.cat((x, x))
        assert m.paired(blind)[0] >= math.log(2) - 1e-12
        if i == 0:
            view = torch.cat((x, x[[1, 0, 3, 2]]))
            assert m.paired(view)[0] < math.log(2) and m.paired(view)[1] == 1
    x = torch.randn(8, 9, dtype=torch.float64, generator=gen, requires_grad=True)
    loss = m.paired(x)[0]
    ja = m.standard(x[:4]) @ m.standard(x[[5, 4, 7, 6]]).T / 0.1
    detached_reference = (
        -0.5 * (ja.log_softmax(0).diag() + ja.log_softmax(1).diag()).mean()
    )
    assert torch.allclose(loss, detached_reference)
    assert torch.allclose(0.1 * torch.autograd.grad(loss, x)[0], m.direction(x))
    # Stopping one side is material, even with the same numeric conditional.
    assert not torch.allclose(
        0.1 * torch.autograd.grad(detached_reference, x)[0], m.direction(x)
    )
    with pytest.raises(ValueError):
        m.paired(x[:7])


class Layer(nn.Linear):
    def apply_to(self, trunk):
        return nullcontext()


@pytest.mark.parametrize("match", [False, True])
def test_recomputed_full_block(monkeypatch, match):
    torch.manual_seed(84)
    model = Layer(6, 11)
    monkeypatch.setattr(m.net, "complete", lambda trunk, x, pos: model(x).tanh())
    monkeypatch.setattr(m.net, "projector", lambda trunk, h: h)
    monkeypatch.setattr(m.prompt, "END", 10)
    data = [
        dict(
            view=i,
            key="p",
            lang="es",
            y=[(i + 1) % 10] * (i % 3 + 1) + [10],
            student=dict(ids=[3, 4] + i % 4 * [3]),
        )
        for i in range(8)
    ]
    states = torch.randn(8, 11, 6)
    blocks = [(data[i : i + 2], states[i : i + 2], None) for i in range(0, 8, 2)]
    vals, n = m.gradient(None, model, blocks, match)
    assert n == sum(len(d["y"]) for d in data)
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    all_states = model(states).tanh()
    terms = []
    for i, r in enumerate(data):
        a = len(r["student"]["ids"]) - 1
        terms.append(
            torch.nn.functional.cross_entropy(
                all_states[i, a : a + len(r["y"])], torch.tensor(r["y"])
            )
        )
    hidden = m.first(all_states, data)
    pred, hit = m.paired(hidden)
    ce = torch.stack(terms).mean()
    (ce + int(match) * 0.10 * pred).backward()
    assert torch.allclose(vals[[0, 2, 3]].float(), torch.stack([8 * ce, pred, hit]))
    for g, p in zip(grads, model.parameters()):
        assert torch.allclose(g, p.grad, atol=1e-6)
    with pytest.raises(ValueError):
        m.gradient(None, model, blocks[::-1], match)
