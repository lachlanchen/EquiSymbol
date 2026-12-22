from types import SimpleNamespace
import pytest
import torch
from torch import nn
from equisymbol import read_gain as cli
from equisymbol.visual_dialogue import reading_gain as g
from research.reading_gain import desk, judge, operate


def test_scope_and_arguments(monkeypatch):
    torch.set_num_threads(1)
    layers = nn.ModuleList(nn.Module() for _ in range(g.BLOCKS + g.START))
    for _, j, key in g.address():
        layer = nn.RMSNorm(g.WIDTH, dtype=torch.bfloat16)
        layer.weight.requires_grad_(False)
        setattr(layers[j], key, layer)
    net = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers))
    )
    base = SimpleNamespace(
        net=net,
        proc=None,
        camera=SimpleNamespace(eye=None),
        lock=object(),
        about=dict(components={"backbone": 88888, "camera": 100}, source="fixture"),
    )
    old = g.snapshot(net.model)
    original = g.identity(old)
    new = {k: v * 1.125 for k, v in old.items()}
    monkeypatch.setattr(g, "read", lambda **k: new)
    monkeypatch.setattr(
        cli.app, "Reader", lambda net, proc, info, eye: SimpleNamespace(about=info)
    )
    with pytest.raises(ValueError), cli.adapted(base, "changed", "wrong"):
        pass
    with pytest.raises(KeyError):
        with cli.adapted(base, "changed", original) as reader:
            assert reader.about["replaced_parameters"] == 81920
            assert reader.about["parameters"] == 88988
            assert reader.lock is base.lock
            assert g.identity(g.snapshot(net.model)) == g.identity(new)
            with pytest.raises(ValueError), cli.adapted(reader, "second", original):
                pass
            raise KeyError()
    assert g.identity(g.snapshot(net.model)) == original
    assert cli.arguments(["--text", "how?", "--out", "x", "--sight"]).arm == "original"
    objects = desk.requests()
    assert len(objects["questions"]) == 16 and len(objects["ordinary"]) == 8
    assert judge.operate is operate and desk.ARMS == ("original", "gain")
