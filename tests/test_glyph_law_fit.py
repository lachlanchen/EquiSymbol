import torch
import pytest
from research.glyph_law import engine, fit


def test_rates():
    assert engine.rates(3, 100, "shared")["paint"] == 0.001
    assert engine.rates(3, 100, "repeat")["paint"] == 0.00003
    assert engine.rates(3, 100, "dense")["page"] == 0.000025
    assert engine.rates(3, 100, "shared")["decoder"] == 0.00015
    assert engine.rates(100, 100, "shared")["paint"] == pytest.approx(0.00008)
    with pytest.raises(ValueError):
        engine.rates(0, 100, "dense")


def test_cursors(tmp_path):
    auth = fit.contract("shared")
    model = torch.nn.Linear(16, 17)
    opt = torch.optim.AdamW(model.parameters())

    def advance():
        opt.zero_grad()
        model(torch.randn(3, 16)).square().sum().backward()
        opt.step()

    def keep(i):
        return fit.save(model, opt, tmp_path, auth, dict(done=i, curve=[{"step": i}]))

    advance()
    key = keep(1)
    advance()
    second = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert fit.restore(model, opt, tmp_path, auth, key)["done"] == 1
    advance()
    assert all(torch.equal(v, second[k]) for k, v in model.state_dict().items())
    key2 = keep(2)
    with pytest.raises(ValueError):
        fit.restore(model, opt, tmp_path, auth, key)
    fit.restore(model, opt, tmp_path, auth, key2)
    (tmp_path / "state1.pt").write_bytes(b"cut off")
    with pytest.raises(ValueError):
        fit.restore(model, opt, tmp_path, auth, key2)
