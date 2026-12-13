"""Raw pixels alone reach both layers. Check the exact gap and unit directions."""

import math
import torch
from radial.stream_entry_vision import (
    Locator,
    WordReader,
    directions,
    pair_scores,
    pixel_scores,
    proposals,
    parameters,
)


def test_bank():
    mat = directions()
    torch.testing.assert_close(mat @ mat.T, torch.eye(27))
    assert torch.all((mat > 0).sum(1) == 64)
    assert math.isclose(float(torch.dist(mat[0], mat[-1])), math.sqrt(2), abs_tol=1e-5)


def test_first_step_is_paired():
    x = torch.rand(3, 1, 32, 160)
    torch.manual_seed(2003)
    a = WordReader("free").eval()
    torch.manual_seed(2003)
    b = WordReader("balanced").eval()
    assert parameters(a) - parameters(b) == 27 * 128
    u, v = a(x), b(x)
    for i in (0, 1):
        assert torch.equal(u[i], v[i])
    for key, m in pair_scores(u, v).items():
        torch.testing.assert_close(m.diagonal(), torch.ones(3), atol=1e-5, rtol=0)
    (u[0].square().sum() + u[1].mean()).backward()
    assert a.letters.grad.abs().sum() > 0
    assert not b.bank.requires_grad


def test_retains_distinct_words():
    q = torch.full((2, 18, 27), -80.0)
    q[0, :, 1] = 80
    q[1, :, 2] = 80
    v = torch.ones(2, 4) / 2
    s = pair_scores((v, q), (v, q))
    torch.testing.assert_close(s["letters"], torch.eye(2))
    torch.testing.assert_close(s["shape"], torch.ones(2, 2))
    assert torch.all(s["both"].diag() > s["both"].flip(0).diag())


def test_locator():
    model = Locator().eval()
    z, edges = model(torch.zeros(1, 1, 1024, 640))
    assert z.shape == (1, 256) and edges.shape == (1, 256, 8)
    peaks = torch.full((256,), -20.0)
    assert not proposals(peaks, edges[0].detach())
    peaks[10] = 2
    peaks[11] = 1
    peaks[80] = 3
    found = proposals(peaks, edges[0].detach())
    assert len(found) == 2 and found[0].word[1] > found[1].word[1]
    assert torch.equal(pixel_scores(torch.eye(2), torch.eye(2)), torch.eye(2))
