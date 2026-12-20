from test_visual_trace import tiny
from test_visual_dialogue_learn import sample
from research.visual_prefill import freeze as f
import torch


def test_real_suffix_mask_and_gradient(monkeypatch):
    trunk = tiny()
    monkeypatch.setattr(f.network, "cut_index", lambda *_: 1)
    cache = sample()
    for i, r in enumerate(cache.turns):
        r["y"] = [i + 1, 5, f.prompt.END]
        r["teacher"] = {"ids": list(range(10 + i, 22 + i))}
        r["anchors"] = list(range(2, 10))
    groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
    delta = f.network.Update(trunk, blocks=2, rank=4).eval().requires_grad_(False)
    begin = f.audit.digest(delta.state_dict())
    ends = []
    for arm in f.learn.ARMS:
        torch.manual_seed(12)
        model = f.learn.ReaderTraining(64, 24, 3)
        if arm == "answer":
            model.requires_grad_(False)
            model.reader.requires_grad_(True)
        f.check(trunk, delta, model, cache, groups[0], True)
        optimizer = torch.optim.AdamW(model.parameters())
        teacher = torch.cat([f.anchor(trunk, cache, g) for g in groups])
        assert teacher.shape == (16, 8, 64)
        result = f.learn.update(
            trunk,
            delta,
            model,
            optimizer,
            (f.complete(trunk, cache, g) for g in groups),
            arm,
            32,
            teacher.float().mean((0, 1)),
        )
        assert result["actions"] == 48 and result["main"] > 0
        assert (result["extra"] is not None) == (arm == "anticipate")
        after = f.check(trunk, delta, model, cache, groups[0], False)
        assert after["changed"] > 0 and after["leaks"] == 0
        ends.append(f.audit.digest(model.reader.state_dict()))
        assert not delta.in_use
        assert all(q.grad is None for z in (trunk, delta) for q in z.parameters())
    assert begin == f.audit.digest(delta.state_dict())
    assert ends[0] != ends[1]
