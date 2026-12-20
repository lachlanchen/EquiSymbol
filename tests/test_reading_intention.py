import math

import torch
import pytest

from equisymbol.visual_dialogue import intention as u, prompt
from test_visual_trace import tiny
from research.reading_intention import reserve as s


def test_probability_and_refusal():
    assert u.Decision((0.2, 0.41, 0.39)).action == "forward"
    a = u.Decision((0.21, 0.06, 0.73))
    assert a.reverse and a.action == "ordinary"
    for bad in [(1, 0, math.nan), (1.01, -0.01, 0), (0.9, 0.3, 0.4)]:
        with pytest.raises(ValueError):
            u.Decision(bad)


def test_transfer():
    torch.manual_seed(1200390)
    state = torch.randn((14, 4, 64))
    net = u.Intent(width=64, hidden=8)
    with pytest.raises(ValueError):
        net.decide(state)
    net.eval()
    a = net.decide(state)
    b = net.decide(state * torch.rand((14, 4, 1)).clamp(min=0.02))
    torch.testing.assert_close(
        torch.tensor([x.distribution for x in a]),
        torch.tensor([x.distribution for x in b]),
    )


def test_actual_end_of_unequal_questions():
    tr = tiny()
    picture = prompt.Plane(torch.randn(16, 1536), (1, 4, 4))
    base = (151652,) + (prompt.IMAGE_ID,) * 4 + (151653,)
    a = prompt.Prompt(base + (48, 5, 7), (picture,))
    b = prompt.Prompt(base + (3, 5, 4, 10, 8, 9, 23, 4), (picture,))
    c = prompt.Prompt((6, 7, 8), ())
    d = prompt.Prompt((6, 7, 8, 9, 10), ())
    for x, y in ((a, b), (c, d)):
        together = u.states(tr, [x, y], layers=(0, 1, 2))
        each = torch.cat([u.states(tr, [z], layers=(0, 1, 2)) for z in [x, y]])
        torch.testing.assert_close(together, each, atol=3e-6, rtol=3e-6)
        assert together.shape == (2, 4, 64)
        assert not torch.allclose(together[0, -1], together[1, -1])
    assert all(not t._forward_pre_hooks for t in tr.language_model.layers)


def test_cleanup_on_exception(monkeypatch):
    tr = tiny()
    query = prompt.Prompt((1, 2, 3), ())

    def bad(*args, **kwargs):
        raise ValueError("Broken transformer")

    monkeypatch.setattr(u.network, "full", bad)
    with pytest.raises(ValueError, match="Broken transformer"):
        u.states(tr, [query], layers=(0, 1, 2))
    assert all(not t._forward_pre_hooks for t in tr.language_model.layers)


def test_two_languages_balanced_unique_forms():
    assert len(s.HELD) == 2
    for group in s.HELD:
        assert len(group) == 16
        xs = [x for triple in group for x in triple]
        assert len(set(xs)) == 48 and all(x.count("@") == 1 for x in xs)
