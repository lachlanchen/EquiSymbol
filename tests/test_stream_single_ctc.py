from itertools import product
import pytest
import numpy as np
import torch
from radial.stream_single_ctc import one_run, winner


def test_enumerate():
    rng = np.random.default_rng(17)
    for t in range(1, 8):
        all_probs = rng.dirichlet(np.ones(4), size=t)
        got = one_run(torch.tensor(all_probs[:, 0]), torch.tensor(all_probs[:, 1:]))
        ref = np.zeros(3)
        for path in product(range(4), repeat=t):
            text = [k for j, k in enumerate(path) if k > 0 and (j == 0 or path[j - 1] != k)]
            if len(text) == 1:
                ref[text[0] - 1] += np.prod([all_probs[j, q] for j, q in enumerate(path)])
        np.testing.assert_allclose(got, ref, atol=1e-14, rtol=1e-14)


def test_hierarchical():
    torch.manual_seed(921)
    for t, v in ((1, 2), (7, 1), (5, 4)):
        for z in (1.0, 4.0):
            a = [torch.randn(9 * v, t, *d) * z for d in [(), (27,), (8,)]]
            w = torch.randn(27, 4, 8) * z
            sparse = winner(a, w, views=v, first=1)
            full = winner(a, w, views=v, all_groups=True)
            torch.testing.assert_close(sparse.indices, full.indices)
            torch.testing.assert_close(sparse.probability, full.probability, atol=1e-14, rtol=1e-12)
            assert (sparse.probability >= sparse.runner_up).all()
            assert (sparse.runner_up >= full.runner_up - 1e-13).all()


def test_certify_even_when_top_group_loses():
    b = torch.tensor([[0.0]])
    g = torch.tensor([[[0.51, 0.49]]]).log()
    q = torch.ones(1, 1, 1)
    w = torch.tensor([[[0.0], [0.0]], [[3.0], [-3.0]]])
    out = winner((b, g, q), w, first=1)
    assert out.opened.item() == 2 and out.indices.item() == 2
    eq = winner((b, g * 0, q), w * 0, first=1)
    assert eq.opened.item() == 2 and eq.indices.item() == 0
    assert eq.probability.item() == eq.runner_up.item() == 0.125


def test_view_pooling():
    # High confidence on alternating values balances two complete paths.
    b = torch.zeros(2, 2)
    q = torch.tensor([[[9.0], [9.0]], [[-9.0], [-9.0]]])
    out = winner((b, torch.zeros(2, 2, 1), q), torch.tensor([[[1.0], [-1.0]]]), views=2)
    assert out.indices.item() == 0 and 0.374 < out.probability.item() < 0.376
    with pytest.raises(ValueError):
        winner((b, torch.zeros(2, 2, 1), q), torch.tensor([[[1.0], [-1.0]]]), views=3)
