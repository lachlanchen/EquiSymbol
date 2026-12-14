import torch
import pytest
from radial.stream_visual_encoder import Context, Configuration
from radial.stream_image_pointer import Page
from radial.stream_attention_transfer import SIDE
from research import train_stream_page_quotation as trial


def small(monkeypatch):
    cfg = Configuration(channels=8, heads=2, depth=2, hidden=72, restore=32)
    monkeypatch.setattr(trial, "Context", lambda: Context(cfg))


def test_identical_new_parameters(monkeypatch):
    small(monkeypatch)
    a, x = trial.new("random")
    _, y = trial.new("fast")
    assert x == y
    pretrained = {"context." + k: v + 0.1 for k, v in a.encoder.state_dict().items()}
    b, z = trial.new("pages", pretrained | {"canvas.dummy": torch.zeros(1)})
    assert x["body"] != z["body"] and x["top"] == z["top"]
    for name, v in b.encoder.state_dict().items():
        assert torch.equal(v, pretrained["context." + name])
    with pytest.raises(ValueError):
        trial.new("pages")
    with pytest.raises(ValueError):
        trial.new("random", pretrained)
    with pytest.raises(RuntimeError):
        trial.new("pages", {"context.trick": torch.ones(1)})


def test_update(monkeypatch):
    small(monkeypatch)
    device = torch.device("cpu")
    batch = Page(
        torch.randint(1, 7, (4, 16)),
        torch.zeros(4, 16, SIDE, dtype=torch.uint8),
        None,
        torch.tensor([[4, 12]] * 4),
    )
    keys = torch.tensor([[96 * 5, 96 * 7]] * 4)
    bank = torch.randn(7, 384)
    evidence = {}
    for arm in ("fast", "random"):
        net, signature = trial.new(arm)
        optimizer = trial.setup(net, device)
        before = net.encoder.optical[1].weight.detach().clone()
        score = trial.update(net, optimizer, batch, keys, bank, trial.WARMUP)
        evidence[arm] = (score, signature, net.encoder.optical[1].weight.detach() - before)
        assert torch.isfinite(score).all()
        assert optimizer.param_groups[0]["lr"] == (0.0005 if arm == "fast" else 0.0001)
        assert optimizer.param_groups[-1]["lr"] == 0.0005
        for p in net.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    assert torch.equal(evidence["fast"][0], evidence["random"][0])
    assert evidence["fast"][1] == evidence["random"][1]
    assert torch.allclose(evidence["fast"][2], 5 * evidence["random"][2], atol=1e-6)


def test_timing_and_guards():
    assert trial.rates(trial.N) == pytest.approx(0.1)
    assert trial.rates(trial.WARMUP) == 1
    assert trial.rates(1) == pytest.approx(1 / trial.WARMUP)
    with pytest.raises(ValueError):
        trial.rates(0)
    with pytest.raises(ValueError):
        trial.bindings("")
    with pytest.raises(ValueError):
        trial.verify(("",))
