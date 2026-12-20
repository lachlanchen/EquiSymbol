import math
import pytest
import torch
from torch.nn import functional as F

from research.paired_meaning.prediction import Predictor, moments, contrast


def test_half_means():
    h = torch.tensor(
        [[0.0, 3, 6, 9, 12, 18, 9], [1, 2, 4, 8, 16, 32, 64], [0, 1, 0, 0, 0, 0, 0]]
    )[..., None]
    keep = torch.tensor(
        [[0, 1, 1, 0, 1, 1, 0], [0, 1, 0, 1, 1, 0, 0], [0, 1, 0, 0, 0, 0, 0]]
    ).bool()
    z = moments(h, keep)
    # Average over all real cells and signed average with shared center.
    torch.testing.assert_close(
        z.squeeze(-1), torch.tensor([[39 / 4, -21 / 4], [26 / 3, -14 / 3], [1, 0]])
    )
    torch.testing.assert_close(
        moments(h.flip(1), keep.flip(1)), z * torch.tensor([1, -1])[None, :, None]
    )
    with pytest.raises((RuntimeError, ValueError)):
        moments(h, torch.zeros_like(keep))


def test_reference_order_splits_only_the_signed_term():
    torch.manual_seed(2)
    query, target = torch.randn(2, 9, 2, 27)
    a = contrast(query, target, ordered=True)
    flip = contrast(query, target * torch.tensor([1, -1])[None, :, None], ordered=True)
    torch.testing.assert_close(a.positive, flip.swapped)
    torch.testing.assert_close(a.swapped, flip.positive)
    assert a.loss().item() != flip.loss().item()
    # Subtracting a common vector inside a minibatch leaves the target invariant.
    shifted = contrast(query, target + torch.randn(1, 2, 27), ordered=True)
    torch.testing.assert_close(a.positive, shifted.positive, atol=1.0e-5, rtol=1.0e-5)
    common = contrast(query, target, ordered=False)
    torch.testing.assert_close(common.positive, common.swapped)
    expected = F.cross_entropy(common.positive, torch.arange(len(query))) + math.log(
        2.0
    )
    torch.testing.assert_close(common.loss(), expected)
    torch.testing.assert_close((a.positive + a.swapped) * 0.5, common.positive)


def test_equal_content_rules_out_unsigned_identification():
    # Both alternatives have the same mean. The centered detail carries the row.
    target = torch.stack((torch.ones(4, 4), torch.eye(4)), 1)
    query = target.clone()
    none = contrast(query, target, ordered=False)
    full = contrast(query, target, ordered=True)
    assert none.counts().tolist() == [0, 0, 0, 4, 0]
    assert full.counts().tolist()[:4] == [0, 4, 4, 0]
    m = 5 * math.sqrt(3) / 2
    expected = math.log1p(
        math.exp(-2 * m) + 3 * math.exp(-4 * m / 3) + 3 * math.exp(-2 * m / 3)
    )
    torch.testing.assert_close(full.loss(), torch.tensor(expected))
    torch.testing.assert_close(none.loss(), torch.tensor(math.log(8.0)))


@pytest.mark.parametrize("mode", ["order", "practice", "mean"])
def test_isolation(mode):
    torch.manual_seed(402)
    predictor = Predictor()
    a = torch.randn(6, 5, 256).requires_grad_(True)
    b = torch.randn(6, 6, 256).requires_grad_(True)
    x = torch.ones(6, 5, dtype=torch.bool)
    y = torch.ones(6, 6, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z = predictor(a, x, b, y, mode)
    assert z.positive.dtype == torch.float32
    z.loss().backward()
    assert b.grad is None
    assert all(
        t.grad is not None and t.grad.isfinite().all() for t in predictor.parameters()
    )
    assert (a.grad is None) == (mode == "practice")
    if a.grad is not None:
        assert a.grad.square().sum().item() > 0.0
    assert (predictor.project[-1].weight.grad[256:].norm() == 0.0).item() == (
        mode == "mean"
    )


def test_score_decomposition():
    from research.paired_meaning.prediction import Scores

    torch.manual_seed(93)
    g, h = torch.randn(2, 19, 19, dtype=torch.float64) * 5
    equal = Scores(g, g)
    for y in [h, torch.zeros_like(h), torch.full_like(h, math.log(2.0))]:
        pair = Scores(g + y, g - y)
        rev = Scores(g - y, g + y)
        right, fee, identity, sign, joint = pair.gains().tolist()
        assert abs(joint - identity - sign) < 1.0e-10
        assert abs(joint - len(g) * (equal.loss() - pair.loss()).item()) < 1.0e-10
        assert joint + rev.gains()[-1].item() <= 1.0e-10
        assert fee >= -1.0e-10
        p = torch.cat(pair, dim=1).softmax(1)
        true = (p[:, :19] + p[:, 19:]).diagonal()
        ratio = (true / g.softmax(1).diagonal()).log().sum().item()
        assert abs(ratio - identity) < 1.0e-10
        assert 0 <= right <= len(g)
        if y.std() < 1.0e-12:
            assert abs(identity) < 1.0e-10
            if y[0, 0] > 0:
                assert joint > 0


def test_anchor_ambiguity():
    torch.manual_seed(214)
    p = torch.randn(6, 2, 7).requires_grad_(True)
    z = contrast(p, torch.zeros_like(p), ordered=True)
    torch.testing.assert_close(z.loss(), torch.tensor(math.log(12)))
    z.loss().backward()
    assert torch.count_nonzero(p.grad) == 0
    with pytest.raises(ValueError):
        contrast(p[:3], p[:3], ordered=True)
