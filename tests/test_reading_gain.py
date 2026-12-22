from types import SimpleNamespace
from hashlib import sha256
import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from equisymbol.visual_dialogue import reading_gain as g


def sample():
    layers = nn.ModuleList(nn.Module() for _ in range(g.START + g.BLOCKS))
    for k, i, key in g.address():
        layer = nn.RMSNorm(g.WIDTH, dtype=torch.bfloat16)
        layer.weight.requires_grad_(False)
        layer.weight.copy_(torch.linspace(-0.5, 1.5, g.WIDTH))
        setattr(layers[i], key, layer)
    return SimpleNamespace(language_model=SimpleNamespace(layers=layers))


def test_conservation_and_analytic_derivative():
    rng = torch.Generator().manual_seed(463)
    q = torch.randn(97, dtype=torch.double, generator=rng)
    v = torch.randn(97, dtype=torch.double, generator=rng)
    z = (torch.randn(97, dtype=torch.double, generator=rng) / 5).requires_grad_()
    p = q.square() / q.square().sum()
    u = (10 * z).tanh()
    h = g.rescale(q, z)
    assert (q @ (h - q)).abs() < 1e-13
    var = p @ (u - p @ u).square()
    torch.testing.assert_close(h.square().sum(), q.square().sum() * (1 + 0.01 * var))
    assert 0.8 <= (h / q).min() and (h / q).max() <= 1.2
    (v @ h).backward()
    torch.testing.assert_close(z.grad, (v * q - p * (v @ q)) * (1 - u.square()))
    torch.testing.assert_close(g.rescale(q, torch.ones_like(z)), q)


def test_bound_is_sharp():
    q = torch.tensor([-1, 1, 0.0], dtype=torch.double)
    h = g.rescale(q, 100 * torch.tensor([1, -1, 0], dtype=torch.double))
    assert (h[:2] / q[:2]).tolist() == [1.1, 0.9]
    torch.testing.assert_close(h @ h, 1.01 * (q @ q))


def test_gradients_and_restoration(tmp_path):
    torch.set_num_threads(1)
    model = sample()
    first = g.snapshot(model)
    origin = g.identity(first)
    a = g.Gain()
    change = {k: m.weight for k, m in g.layers(model).items()}
    assert g.COUNT == 81920 == sum(p.numel() for p in a.parameters())
    assert g.identity(a.freeze(model)) == origin
    rng = torch.Generator().manual_seed(2072)
    with torch.no_grad():
        for p in a.parameters():
            p.copy_(torch.randn(g.WIDTH, generator=rng) * 0.02)
    fitted = a.freeze(model)
    assert g.identity(fitted) != origin
    f = tmp_path / "answer.safetensors"
    save_file(fitted, f)
    opened = g.read(f, digest=sha256(f.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        g.read(f, digest=origin)
    src = torch.randn(2, g.WIDTH, generator=rng, dtype=torch.bfloat16)

    def score():
        return torch.stack(
            [
                getattr(model.language_model.layers[i], key)(src)
                for k, i, key in g.address()
            ]
        )

    base = score()
    with a.apply_to(model):
        with pytest.raises(RuntimeError), a.apply_to(model):
            pass
        for _ in range(2):
            trained = score()
            trained.float().square().sum().backward()
    assert torch.equal(score(), base) and not torch.equal(trained, base)
    assert all(
        torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in a.parameters()
    )
    with pytest.raises(ArithmeticError), g.install(model, opened, origin=origin):
        assert torch.equal(score(), trained) and not score().requires_grad
        with pytest.raises(ValueError), g.install(model, opened, origin=origin):
            pass
        raise ArithmeticError
    assert torch.equal(score(), base)
    assert all(m.weight is change[k] for k, m in g.layers(model).items())
    with pytest.raises(RuntimeError), a.apply_to(model):
        raise RuntimeError()
    assert not a.in_use and torch.equal(score(), base)
