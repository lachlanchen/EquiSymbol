import pytest
import torch

from radial.stream_visual_encoder import Painter, Configuration, EYE, MASK, PAD, TURN, GLYPH, modes


def sample():
    torch.manual_seed(250582)
    model = Painter(Configuration(32, 4, 128, 160, 4, 3, 64))
    x = torch.rand(4, 32, EYE)
    roles = torch.full((4, 32), GLYPH)
    roles[:, 15] = TURN
    roles[:, 5:9] = MASK
    return model, x, roles, torch.tensor([[5, 6, 7, 8]]).expand(4, 4)


def test_pixel_path_is_exclusive_with_gradient():
    m, x, r, s = sample()
    x.requires_grad_(True)
    ink, logits = m(x, r, s)
    ink.retain_grad()
    decisions = modes(logits)
    pixels = m.draw(x, r, s)
    assert torch.equal(ink, pixels.flatten(-2).float() / 255.0)
    for a, b in zip(decisions, m.names.interpret(pixels), strict=True):
        assert torch.equal(a, b)
    logits[..., 1].sum().backward()
    assert ink.grad.abs().sum() > 0 and x.grad[:, :5].abs().sum() > 0 and x.grad[:, 9:].abs().sum() > 0
    assert x.grad[r != GLYPH].abs().sum() == 0
    assert all(v.grad is not None and v.grad.isfinite().all() for v in m.parameters())


def test_changed_images_do_not_leak():
    m, x, r, s = sample()
    a = m.draw(x, r, s)
    x[r != GLYPH] = torch.randn_like(x[r != GLYPH])
    assert torch.equal(a, m.draw(x, r, s))
    y = m.draw(x, r, s.flip(-1))
    assert torch.equal(a, y.flip(1))
    with pytest.raises(ValueError):
        m.draw(x[:, :-1], r[:, :-1], s)
    with pytest.raises(ValueError):
        m.names.interpret(a.float())


def test_padding_and_shorter_batch():
    m, x, r, s = sample()
    r[:, 24:] = PAD
    with torch.no_grad():
        a = m(x, r, s, attend=r != PAD)
        b = m(x[:, :24], r[:, :24], s)
    torch.testing.assert_close(a[0], b[0], atol=1 / 255, rtol=0)
    assert m.sizes()["total"] == sum(p.numel() for p in m.parameters())
    with pytest.raises(ValueError):
        Configuration(heads=7)
