from test_visual_trace import tiny
from test_visual_dialogue_learn import sample
from research.parallel_reading import freeze as f, loss
import torch


def test_real_split_and_both_objectives(monkeypatch):
    trunk = tiny()
    monkeypatch.setattr(f.network, "cut_index", lambda *_: 1)
    cache = sample()
    for i, z in enumerate(cache.turns):
        z["y"] = [5] + ([7] if i % 4 >= 2 else []) + [f.prompt.END]
    groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
    records = []
    for arm in loss.MODES:
        torch.manual_seed(383)
        delta = f.network.Update(trunk, blocks=2, rank=4)
        opt = torch.optim.AdamW(delta.parameters())
        with torch.no_grad():
            for item in delta.deltas.values():
                item.expand.normal_(mean=0.0, std=0.01)
        start = f.learn.digest(delta.state_dict())
        d = f.equivalence(trunk, delta, cache, groups[0])
        assert d["prompt_change"] == d["split_max"] == 0
        report = loss.update(
            trunk,
            delta,
            opt,
            (f.states(trunk, cache, g) for g in groups),
            arm,
            new=True,
            step=32,
            count=1536,
        )
        end = f.learn.digest(delta.state_dict())
        assert start != end and report["fork"] > 0 and report["n"] == 16
        assert not any(v.grad is not None for v in trunk.parameters())
        records.append((start, end, report))
    a, b = records
    assert a[0] == b[0] and a[1] != b[1]
    assert a[2]["ce"] == b[2]["ce"] and a[2]["norm"] != b[2]["norm"]
