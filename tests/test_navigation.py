import numpy as np
import torch

from equisymbol.reading_on import navigation as n
from research.reading_navigation import course as k, lessons as lsn, fixture


def test_loss_and_gradient():
    for strength in [0.0, 0.25]:
        result = fixture.check(strength)
        assert result["gradient"] < 1e-12 and result["total"] < 1e-12


def test_best_route_is_not_always_on_highest_mass_window():
    # Uniform intervals. The longer leading passage splits its mass six ways.
    x = torch.zeros(1, 2, 3)
    p = n.energy(x, x, torch.zeros(3), torch.tensor([[3, 1]]))
    page, a, b, c, m = n.best_route(torch.tensor([[0.6, 0.4]]).log(), p)
    assert (page, a, b, c) == (0, 1, 0, 1)
    torch.testing.assert_close(m.exp(), torch.tensor([0.4]))
    assert p.exp()[0, 0].count_nonzero() == 6


def test_pack_masks_and_alignment():
    addresses = {"x" * 12: (1, 0, 0), "zz" + "x" * 12: (1, 1, 0)}
    choices = [(key, 2) for key in addresses]
    rows = np.array([lsn.pack("Y", "xx", addresses, choices, 1, 0)], dtype=lsn.TABLE)
    w, x, lens, q, y, ny, mask, score, valid, sizes = k.assemble(rows, [0], "cpu")
    assert (
        x.shape == (4, 24)
        and w == 14
        and valid.tolist() == [[True, True, False, False]]
    )
    assert mask.sum() == 22 and not mask[0, 1, 1] and mask[0, 1, 2]
    assert lens.tolist() == [16, 18, 16, 16] and q.tolist() == [1] * 4
    assert ny[0] == 2 and score.sum() == 4 and torch.all(x[:, 1] == ord("Y"))
    assert torch.all(x[:, 2] == 0) and torch.all(x[0, 3:15] == ord("x"))
    assert torch.all(x[0, 15:] == 0) and torch.all(x[1, 3:5] == ord("z"))


def test_ties_use_earlier_start_then_shorter():
    x = torch.zeros(2, 3)
    logs = n.energy(x, x, torch.zeros(4), torch.tensor([3, 3]))
    assert tuple(map(int, n.best_route(torch.zeros(2), logs)[:4])) == (0, 0, 0, 1)


def test_long_and_short_questions_in_the_same_bucket():
    p = "字" * 224
    r = lsn.pack("文" * 80, "字", {p: (1, 2, 3)}, [(p, 1), (p, 1)], 0, 0)
    t = lsn.pack("文" * 3, "字", {p: (1, 2, 3)}, [(p, 1), (p, 1)], 0, 1)
    _, x, n, q, *_ = k.assemble(np.array([r, t], dtype=lsn.TABLE), [0, 1], "cpu")
    assert n[4] == 230 and q[4] == 3 and x.shape == (8, 312)
    assert torch.all(x[4, 5:229] == ord("字")) and torch.all(x[4, 229:] == 0)


def test_upper_blocks_have_gradients_and_earlier_features_agree():
    from equisymbol.ink_span import context
    from equisymbol.reading_on import model

    lang = context.Reader(4, depth=0)
    lang.reader.body = torch.nn.ModuleList([TinyBlock() for _ in range(11)])
    net = n.Navigator(lang)
    x = torch.tensor([[0, 1, 0, 2, 3, 0, 0]])
    args = torch.randn(4, 768), x, torch.tensor([6]), torch.tensor([1])
    values, score = net.encode(*args)
    expected = model.features(lang, *args)
    assert torch.equal(values, expected[2]) and torch.equal(score, expected[3])
    score.square().sum().backward()
    assert all(
        (layer.scale.grad is not None) == (i >= 6)
        for i, layer in enumerate(lang.reader.body)
    )


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(768))

    def forward(self, x, mask):
        return x * self.scale
