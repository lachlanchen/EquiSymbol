from copy import deepcopy
import numpy as np
import pytest
import torch
from equisymbol import line_encoder as net, line_alphabet as a
from research.printed_lines import strips


def test_simplex():
    h = net.basis()
    assert h.shape == (97, 96)
    eye = torch.eye(97, dtype=torch.float64)
    torch.testing.assert_close(h @ h.T, eye - 1 / 97, atol=1e-14, rtol=0.0)
    g = torch.Generator().manual_seed(123)
    x = torch.randn(6, 97, dtype=torch.float64, generator=g)
    p = (x @ h) @ h.T
    torch.testing.assert_close(p, x - x.mean(1, keepdim=True))
    torch.testing.assert_close(p.softmax(1), x.softmax(1))
    assert (torch.pdist(h) - 2**0.5).abs().max() < 1e-13


def test_shapes():
    chars = a.codes()
    assert len(chars) == len(set(chars.values())) == 95
    assert chars[" "] > 0 and a.UNREGISTERED not in chars.values()
    assert [k for k, _, _ in a.glyphs()] == sorted(k for k, _, _ in a.glyphs())
    src = np.full((20, 600), 255, dtype=np.uint8)
    strip, width = a.fit_ink(src)
    assert strip.shape == (32, width + 16)
    assert not strip[:, :8].any()
    assert not strip[:, -8:].any()
    with pytest.raises(ValueError):
        a.fit_ink(src[:0])


def test_deployment():
    torch.set_num_threads(1)
    model = net.Eye().eval()
    src = torch.randint(0, 256, (3, 32, 160), dtype=torch.uint8)
    with torch.no_grad():
        out = model(src)
        assert out.isfinite().all() and out.shape == (3, 40, 97)
        torch.testing.assert_close(out.mean(2), torch.zeros(3, 40), atol=1e-6, rtol=0.0)
        assert torch.allclose(out[:1], model(src[:1]), rtol=2e-4, atol=3e-6)
        with pytest.raises(ValueError):
            model(src.float())


def test_prediction():
    torch.set_num_threads(1)
    student = net.Eye()
    mentor = deepcopy(student).requires_grad_(False).eval()
    aux = net.Predictor()
    src = torch.randint(0, 256, (4, 32, 384), dtype=torch.uint8)
    x = student.scan(src)
    seed = torch.Generator().manual_seed(459)
    mask = net.positions(x, 7, seed)
    assert mask.any() and not mask.all()
    with torch.no_grad():
        shifted = x.clone()
        shifted[mask] = 999
        assert torch.equal(
            aux.predict(student, x, mask), aux.predict(student, shifted, mask)
        )
    loss = aux(student, mentor, src, x, mask)
    loss.backward()
    assert loss > 0 and torch.isfinite(loss)
    assert (
        aux.occlusion.grad.abs().sum() > 0
        and student.scan.network[0][0].weight.grad.abs().sum() > 0
    )
    assert all(p.grad is None for p in mentor.parameters())
    assert student.map.weight.grad is None


def test_training_views():
    rng = np.random.default_rng(24)
    for path, _ in strips.faces():
        t = "Where did they use attention?"
        offset, part = strips.phrase_pick(t, rng)
        assert 0 < len(part) <= strips.LENGTH and t[offset : offset + len(part)] == part
        img, w = strips.render(part, path, 21, rng)
        assert img.shape == (32, 768) and w > 0 and img.max() > 50
