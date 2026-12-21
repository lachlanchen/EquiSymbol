import torch
import pytest
from equisymbol.visual_dialogue import amount_lens as lens


def test_basis():
    W = lens.simplex(15).double()
    assert W.shape == (14, 15)
    basis = torch.eye(15, dtype=W.dtype)
    torch.testing.assert_close(W.T @ W, basis - 1 / 15, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(W @ W.T, torch.eye(14, dtype=W.dtype))
    scores = torch.linspace(-1000, 1000, 15, dtype=W.dtype)
    torch.testing.assert_close(((scores @ W.T) @ W).softmax(-1), scores.softmax(-1))


def test_placement():
    data = torch.full((1, 96, 64, 12), -3.0)
    data[0, 12, 34] = 0
    data[0, 12, 34, 0] = 8.5
    other = data.clone()
    other[0, 12, 35, 0] = 8.4999
    g, u = lens.pick(other)
    assert u[0, 0, 0] > 0.98
    assert u[0, 1, 0] < 0.05
    torch.testing.assert_close(
        g[0, 0], torch.tensor([34.5 / 64, 12.5 / 96, 0.10, 0.025, 0.0])
    )
    x = lens.window(g[:, :1])
    torch.testing.assert_close(x.mean((0, 1, 2, 3)), g[0, 0, :2])
    image = torch.arange(512, dtype=torch.float32)[None, None, None, :].expand(
        1, 1, 768, 512
    )
    got = lens.sample(image, x)
    torch.testing.assert_close(got.mean(), g[0, 0, 0] * 512 - 0.5)
    assert lens.decode([1, 1, 2, 0, 2, 3, 0, 0, 12, 12, 1, 0]) == "0112,0"
    with pytest.raises(ValueError):
        lens.decode([15])


def test_chain():
    torch.manual_seed(1200429)
    frames = torch.rand(1, 1, *lens.HIGH)
    detector = lens.Retina().eval()
    pen = lens.Pen().eval()
    read = lens.Allocation().eval()
    with torch.inference_mode():
        z = detector(torch.nn.functional.avg_pool2d(frames, 2))
        g, u = lens.pick(z, 4)
        bands = lens.sample(frames, lens.window(g, True))
        strips = lens.sample(frames, lens.window(g))
        emitted = pen(strips)
        evidence, local = read(bands, g, u)
        order = torch.tensor([1, 3, 2, 0])
        moved, _ = read(bands[order], g[:, order], u[:, order])
        assert z.shape == (1, 96, 64, 12) and emitted.shape == (4, 40, 15)
        assert evidence.shape == (1, 5, 5) and local.shape == (1, 4, 6)
        assert all(v.isfinite().all() for v in [z, g, emitted, evidence, local])
        together = torch.cat((torch.zeros(1, dtype=torch.long), order + 1))
        torch.testing.assert_close(
            evidence[:, :, together], moved, atol=2e-6, rtol=2e-6
        )
    assert (
        sum(p.numel() for m in (detector, pen, read) for p in m.parameters())
        < 9_000_000
    )
