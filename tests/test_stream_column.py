import itertools

import numpy as np
import torch
from torch.nn.functional import ctc_loss

from radial.stream_column import single_logmass, Observations, FEATURES
from research.train_stream_column import objective, plans


def test_exhaustive_one_glyph_ctc():
    rng = torch.Generator().manual_seed(321)
    for frames in (1, 2, 3, 4, 6):
        p = torch.randn((2, frames, 4), dtype=torch.float64, generator=rng).log_softmax(-1)
        got = single_logmass(p)
        expect = torch.zeros_like(got)
        for path in itertools.product(range(4), repeat=frames):
            spelling = [k for k, _ in itertools.groupby(path) if k]
            if len(spelling) == 1:
                expect[:, spelling[0] - 1] += p[:, range(frames), path].sum(-1).exp()
        assert torch.allclose(got.exp(), expect, atol=1e-14, rtol=1e-13)
        for k in range(1, 4):
            direct = ctc_loss(
                p.transpose(0, 1), torch.tensor([[k], [k]]), [frames] * 2, [1] * 2, reduction="none"
            )
            assert torch.allclose(got[:, k - 1], -direct, atol=1e-14, rtol=1e-13)


def test_gradient_marginal_variants():
    r = np.random.default_rng(666)
    pages = [(r.normal(size=(55, FEATURES)), np.array(k)) for k in ([2, 3], [1], [2, 8, 10])]
    w = r.normal(size=FEATURES)
    v = r.normal(size=FEATURES)
    _, g = objective(w, pages, 0.03)
    num = (objective(w + 1e-6 * v, pages, 0.03)[0] - objective(w - 1e-6 * v, pages, 0.03)[0]) / 2e-6
    assert abs(g @ v - num) < 1e-8
    assert plans([({}, None), ({}, np.zeros(5))], [np.array([1]), np.array([])])[1] == dict(
        no_stream=1, no_subject=1
    )


def test_relabel_and_reversal():
    r = np.random.default_rng(655)
    a, b = (r.dirichlet(np.ones(9), 7) for _ in range(2))
    q = Observations(a, b)
    order = r.permutation(9)
    assert np.array_equal(Observations(a[:, order], b[:, order]).features(), q.features()[order])
    rev = q.subset(slice(None, None, -1))
    f, g = q.features(), rev.features()
    assert f.shape == (9, 32)
    assert np.allclose(f[:, 0::4], g[:, 0::4])
    assert np.allclose(f[:, 1::4], g[:, 1::4])
    assert not np.allclose(f[:, 2::4], g[:, 2::4])
    assert np.array_equal(f[:, 3::4], q.subset(slice(-1, None)).features()[:, 1::4])


def test_duration_and_no_second_run():
    p = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.double)
    assert single_logmass(p.log()).exp().tolist() == [1.0, 0.0]
    q = p[[0, 2, 1]]
    assert single_logmass(q.log()).exp().tolist() == [0.0, 0.0]
