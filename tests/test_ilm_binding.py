import pytest
import torch
from radial.ilm.binding import Binding
from research.check_ilm_binding import suite, extremes, check_trial


def test_marginal_and_partial():
    assert suite(50)["totals"]["roles4"] > 0
    extremes()


def test_exact_boost_tie_and_reordered_groups():
    x = torch.tensor([[[[0.0, 0.0, -10.0], [-3.0, 0.0, -20.0]]]], dtype=torch.float64)
    g = torch.tensor([[1, 0]])
    assert Binding(x, g).best().positions.tolist() == [[[0, 1]]]
    assert Binding(x, g, 4).best().positions.tolist() == [[[1, 1]]]
    x[0, 0, 0, 0] = torch.tensor(4.0, dtype=x.dtype).log()
    assert Binding(x, g, 4).best().positions.tolist() == [[[0, 1]]]
    # The first image is unchanged. The second controls the lexicographic tie.
    x = torch.tensor([[[[8.0, -40.0, -10.0], [0.0, -1.0, -1.0]]]], dtype=torch.float64)
    x[0, 0, 1, 1] = torch.tensor(4.0, dtype=x.dtype).log()
    assert Binding(x, g, 4).best().positions.tolist() == [[[0, 0]]]
    x.zero_()
    assert Binding(x, g, 4).best().positions.tolist() == [[[0, 0]]]


def test_disjoint_support_and_singletons():
    for k in (1, 2, 3):
        x = torch.full((1, 2, k, 5), -torch.inf, dtype=torch.float64)
        for i in range(k):
            x[:, :, i, i] = 0
        y = Binding(x, torch.tensor([[0, 1, 2, 3]]), 2)
        assert y.best().positions[0, 0].tolist() == list(range(k))
        assert torch.all(y.log_prob(torch.full((1, 2, k), -1, dtype=torch.long)) == 0.0)
        assert y.log_prob(torch.full((1, 2, k), -2, dtype=torch.long)).isneginf().all()
        check_trial(
            x,
            torch.tensor([[0, 1, 2, 3]]),
            torch.full((1, 2), 2.0, dtype=x.dtype),
            torch.arange(k)[None, None].expand(1, 2, -1),
        )


def test_decline_and_padding():
    x = torch.tensor([[[[0.0, 5.0, 100.0, 4.0], [4.0, 0.0, 3.0, 3.0]]]])
    g = torch.tensor([[0, 1, -1]])
    assert Binding(x, g, 20).best().positions.tolist() == [[[-2, -2]]]
    assert Binding(x, g, 1).best().positions.tolist() == [[[1, 0]]]
    s = Binding(x, g, 20).marginals()
    assert (s[..., 2] == 0.0).all()


def test_invalid():
    x = torch.randn(1, 2, 2, 5)
    valid = torch.tensor([[0, 1]])
    for m in [0.5, -1, float("inf"), float("nan"), torch.ones(2, 2, 2)]:
        with pytest.raises(ValueError):
            Binding(x, valid, m)
    for g in [torch.tensor([[0, 2]]), valid.float(), valid[:, :0]]:
        with pytest.raises(ValueError):
            Binding(x, g)
    with pytest.raises(ValueError):
        Binding(x.fill_(-torch.inf), valid)
    with pytest.raises(ValueError):
        Binding(torch.zeros_like(x), valid).log_prob(torch.full((1, 2, 2), -3))
