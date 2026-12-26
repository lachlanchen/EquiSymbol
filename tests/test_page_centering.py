import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue import page_search as s, page_centering as m
from research.page_centering import fit, recount, grade, write, seal, rank


def soft(*ids):
    return torch.nn.functional.one_hot(
        torch.tensor(ids)[:, None].expand(-1, 16), 16
    ).float()


def page(*ids):
    return s.pack(soft(*ids).argmax(-1))


def test_true_winner_keeps_its_path():
    cards = [page(0), page(3, 1)]
    q = soft(0) * 0.6 + soft(1) * 0.4
    model = m.Center(
        soft(0, 1, 2), [(soft(i), torch.tensor([8])) for i in range(3)], (4, 3, 0)
    )
    offsets = model.index(cards)
    r = m.Center.restore(model.dump(), "cpu").select(q, cards, offsets)
    assert (r.raw.winner, r.adjusted.winner) == (0, 1)
    assert r.adjusted.path == (1,)
    assert abs(r.adjusted.scores[1] / r.denominator - 0.4) < 1e-6


def test_exact_integer_comparison_and_ties():
    assert m.winner(m.scores([3, 5], [1, 3], 4, 4, 4)) == 0
    assert m.winner(m.scores([3, 5], [1, 3], 4, 4, 0)) == 1
    assert m.guard([10, 5], [5, 5])["certified"] is False
    assert m.guard([110, 105], [6, 5])["certified"] is True
    with pytest.raises(ValueError):
        m.scores([3], [2], 1, 1, True)


def test_centroid_can_lose_halfthe_background():
    pages = [page(0, 1), page(0)]
    q = soft(0, 1)
    both = m.offset(q, torch.tensor([1, 1]), pages)
    averaged = m.offset(q.mean(0, keepdim=True), torch.tensor([2]), pages)
    assert both == (s.SCALE * 2, s.SCALE)
    assert averaged == (s.SCALE, s.SCALE)


def test_grid_joint_uses_second_question():
    y = np.zeros((6, 9), bool)
    y[0, :3] = True
    y[1, 1:] = True
    y[2, 2] = True
    y[3, 4] = True
    y[4, 1] = True
    y[5, 5] = True
    best, score = fit.choose(y, np.array([0, 0, 1, 2, 0, 2]))
    assert best == (1, 2, 4) and score["after"] == (2, 5)
    assert rank.s.FAMILIES == grade.s.FAMILIES and seal.write is write


def test_prune_and_reweight():
    a = soft(*([0] * 22 + [1] * 21 + [2] * 5))
    (z, n), report = fit.cluster(a, np.random.default_rng(17), 3)
    assert int(n.min()) >= 8 and int(n.sum()) == len(a)
    assert torch.allclose((z * n[:, None, None]).sum(0), a.sum(0), atol=1e-5)
    assert report["codes"] <= 3
    with pytest.raises(ValueError):
        m.Center(soft(0, 1, 2), [(soft(0), torch.tensor([1]))] * 3, (1, 1, 1))


def test_raw_scoring_matches_other_engine():
    g = torch.Generator().manual_seed(22)
    p = torch.randint(256, (97, 8), generator=g, dtype=torch.uint8)
    q = torch.softmax(torch.randn((37, 16, 16), generator=g), -1)
    ref = recount.kernel(q.numpy(), p.numpy().tobytes())
    assert np.array_equal(ref, s.lookup(q, p).numpy())
    assert m.offset(q, torch.ones(len(q), dtype=torch.int64), [p]) == (
        int(ref.max(1).sum()),
    )


def test_strata_cover_constant_question():
    assert torch.equal(fit.sample(soft(4), np.random.default_rng(1)), soft(4, 4, 4, 4))
