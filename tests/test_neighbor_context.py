from fractions import Fraction as Q
import numpy as np
import pytest
import torch
from equisymbol.document_eye import neighbors as n, observe


def data(sz):
    torch.manual_seed(7)
    model = n.Context(12, 16)
    prior = torch.randn((29, 12))
    page = torch.rand(1, sz, observe.CHANNELS)
    page[:, :, : n.K] = torch.stack(
        [torch.randperm(len(prior))[: n.K] for _ in range(sz)]
    )
    page[:, :, n.K : 2 * n.K] = torch.softmax(4 * page[:, :, n.K : 2 * n.K], -1)
    live = torch.ones((1, sz), dtype=torch.bool)
    return model, prior, page, live


def test_ratio_population_with_repeated_choices():
    # Conditional probability of this optical observation and the flank.
    base = [Q(1, 7), Q(2, 7), Q(4, 7)]
    optics = [Q(1, 8), Q(3, 8), Q(1, 16)]
    side = [Q(1, 4), Q(1, 16), Q(7, 8)]

    def law(a):
        return [v / sum(a) for v in a]

    local = law([a * b for a, b in zip(optics, base)])
    other = law([a * b for a, b in zip(side, base)])
    true = law([a * b * c for a, b, c in zip(optics, side, base)])
    estimation = law([v * u / p for v, u, p in zip(local, other, base)])
    assert estimation == true and law([v * u for v, u in zip(local, other)]) != true
    order = [2, 0, 2]
    carried = [other[i] / base[i] for i in order]
    concrete = [
        other[i] * base[j] * base[k]
        for i, j, k in (order, order[1:] + order[:1], order[2:] + order[:2])
    ]
    assert law(carried) == law(concrete)


def test_no_self_path_including_first_last_padding_and_edges():
    model, prior, page, live = data(155)
    page.requires_grad_(True)
    _, preds, _ = model(page, live, prior)
    for i in [0, 1, 48, 75, 154]:
        grad = torch.autograd.grad(preds[0, i].sum(), page, retain_graph=True)[0][0]
        at = torch.arange(len(grad))
        within = (abs(at - i) <= n.RADIUS) & (at != i)
        assert torch.equal(grad.abs().sum(-1) > 0, within)
        assert (grad[:, 2 * n.K + 6 :] == 0).all()
        altered = page.detach().clone()
        altered[0, i] = torch.rand_like(altered[0, i])
        v = model(altered, live, prior)[1]
        assert torch.equal(v[0, i], preds[0, i])
    cut = 51
    live[:, cut:] = False
    padded = model(page, live, prior)[1][:, :cut]
    pred = model(page[:, :cut], live[:, :cut], prior)[1]
    torch.testing.assert_close(pred, padded, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("width", [1, 3, 64, 65, 129])
def test_complete_one_pass_matches_isolated_positions(width):
    model, prior, page, live = data(width)
    original = page[0].numpy().copy()
    result = n.read(model, prior, original, control=True)
    logits, pred, table = model(page, live, prior)
    np.testing.assert_array_equal(result.scores, logits[0].detach().numpy())
    flipped = pred[0].roll(width // 2, 0)
    for i, vec in enumerate(flipped):
        for k in range(n.K):
            torch.testing.assert_close(
                torch.tensor(result.shifted_scores[i, k]),
                (vec * table[int(original[i, k])]).sum(),
            )
    combined = n.combine(page[..., n.K : 2 * n.K], logits, page[..., : n.K])
    np.testing.assert_allclose(
        result.corrected[:, n.K : 2 * n.K],
        combined[0].softmax(-1).detach().numpy(),
        rtol=4e-6,
        atol=1e-7,
    )
    np.testing.assert_array_equal(page[0].numpy(), original)
    assert (result.corrected[:, : n.K] == original[:, : n.K]).all()
    assert (result.corrected[:, 2 * n.K :] == original[:, 2 * n.K :]).all()
    assert all(value in row[: n.K] for row, value in zip(original, result.labels))


def test_unchanged_tokens_and_gaps_and_errors():
    model, prior, _, _ = data(1)
    fixed = observe.sharp([-1, 0, 15, 26, -1])
    assert np.array_equal(n.read(model, prior, fixed).corrected, fixed)
    assert not n.read(model, prior, fixed[:0], control=True).labels.size
    damaged = fixed.copy()
    damaged[0, 0] = np.nan
    with pytest.raises(ValueError):
        n.read(model, prior, damaged)
    damaged[0, 0] = 29
    with pytest.raises(ValueError):
        n.read(model, prior, damaged)
    with pytest.raises(ValueError):
        n.reweight(fixed, np.zeros((len(fixed), 2)))
    damaged[0, 0] = 0
    damaged[0, n.K] = -1
    with pytest.raises(ValueError):
        n.read(model, prior, damaged)


def test_ties_follow_camera_order_and_underflow_is_a_measurable_floor():
    fixed = observe.sharp([4, 4])
    fixed[:, : n.K] = [4, 0, 2, 1, 3]
    fixed[0, n.K : 2 * n.K] = 0.2
    raw = np.zeros((2, n.K), np.float32)
    raw[1, 3] = 55.0
    p = n.reweight(fixed, raw)
    assert n.winners(p).tolist() == [4, 1]
    with pytest.raises(ValueError):
        n.reweight(fixed, raw + np.nan)
