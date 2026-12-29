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
