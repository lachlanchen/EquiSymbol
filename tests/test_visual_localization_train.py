import pytest
import torch
from research.visual_localization import train as train
from equisymbol import ink_pointer as ink


def sample():
    shape = [8, 3, 25, 40]
    return [
        dict(
            boxes=[[i * 9, 0, i * 9 + 7, 8] for i in range(n)],
            lines=[0] * n,
            scores=[0.93] * n,
            size=[9, n * 9],
            queries=[dict(targets=[[1, 3]]), dict(targets=[[0, 1], [2, 3]])],
        )
        for n in shape
    ]


def test_course_and_rate():
    course, plan = train.batch_plan([sample()] * 5)
    assert plan["passes"] == 10 and plan["questions"] == 400
    assert min(train.rate(t, 1000) for t in range(1, 1001)) > 0
    assert train.rate(50, 1000) == pytest.approx(0.00035)
    assert train.rate(1000, 1000) == pytest.approx(0.000035)
    assert train.batch_plan([sample()] * 5)[1] == plan
    assert any(length == 40 for _, length, _ in train.limits(course))


def test_parameter_and_score_paths(tmp_path):
    torch.manual_seed(28213)
    g = sample()
    idx = train.b.index(g)
    z = {
        k: (
            torch.randint(0, 100, d).byte()
            if k == "attention"
            else ink.trace.pack(torch.randn(d))
        )
        for k, d in train.c.tiles(g).items()
    }
    data = train.b.Table(idx, z)
    before = []
    for arm in train.LEARN:
        device = torch.device("cpu")
        net, op, init = train.initialize(arm, device)
        before.append(init)
        record = train.update(net, op, data.batch(40, [0, 1, 2, 4, 7]), 1, 50, 32)
        stats = train.summarize(record[None], 5, arm)
        assert stats["peak_norm"] > 0
        assert all(p.grad is not None for p in net.parameters())
        assert train.digest(net.state_dict()) != init
        cp = train.final_checkpoint(
            net, tmp_path / (arm + ".safetensors"), data.batch(8, [0, 1])[0], device
        )
        assert cp["reloaded"] == 2 and cp["parameters"] > 0
    assert before[0] != before[1] and before[1] == before[2]
    with pytest.raises(FloatingPointError):
        train.summarize(
            torch.tensor([[1.0, torch.nan, 1.0, 0.0, 1.0, 0.0]]), 1, "visual"
        )
