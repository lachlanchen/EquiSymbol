from types import SimpleNamespace
import torch
import pytest
from research.follow_ink import fit as f, freeze as fr, machine as m


def test_all_rows_signature():
    order, shards = f.order(868)
    assert len(shards) == 218
    for epoch in (0, 1):
        seq = order[868 * epoch : 868 * (epoch + 1)]
        assert sorted(seq) == list(range(868))
    assert [len(g) for e, b, s, g in shards if b == 864] == [4, 4]
    assert (
        m.consumed(dict(uuid="A", millijoules=100), dict(uuid="A", millijoules=600))
        == 0.5
    )
    assert m.consumed(dict(uuid="A", millijoules=100), {}) is None


def test_cache(tmp_path):
    g = [1, 0]
    x = torch.randn(2, 8, 2048, dtype=torch.bfloat16)
    pos = torch.arange(8).view(1, 1, -1).expand(4, 2, 8)
    lengths = [4, 5]
    y = [[12, 123], [47, 123]]
    stub = SimpleNamespace(device="cpu")
    last = x[[0, 1], [3, 4]]
    rows = [dict(student=dict(ids=[0] * k), y=v) for k, v in zip(lengths, y)]
    bank = SimpleNamespace(rows=rows[::-1])
    book = {}
    fr.blocks.add(book, 0, 0, g, (x, pos, last, lengths, y))
    path = tmp_path / "chunk"
    rec = fr.blocks.export(path, book, 0, [[g]])
    with fr.blocks.reader(path, rec, 0, [[g]]) as fd:
        r, got, p = fr.recover(fd, stub, bank, 0, 0, g)
        assert r == rows and torch.equal(x, got) and torch.equal(pos, p)
        with pytest.raises(ValueError):
            fr.recover(fd, stub, bank, 0, 0, g[::-1])
        bank.rows[0]["y"][-1] = 124
        with pytest.raises(ValueError):
            fr.recover(fd, stub, bank, 0, 0, g)


def test_guarded_resume(tmp_path):
    layer = torch.nn.Linear(3, 4)
    opt = torch.optim.AdamW(layer.parameters())
    layer(torch.eye(3)).sum().backward()
    opt.step()
    original = layer.weight.detach().clone()
    state = tmp_path / "fit.state"
    rows = [dict(step=1, batch=2, labels=60, lr=f.l.rate(1, 3))]
    f.checkpoint(state, layer, opt, ["bound"], rows, [{}])
    with torch.no_grad():
        layer.weight.zero_()
    assert f.recover(state, layer, opt, ["bound"], [2, 1, 3]) == (rows, [{}])
    assert torch.equal(original, layer.weight)
    for k, o in [(["other"], [2, 1, 3]), (["bound"], [1, 2, 3])]:
        with pytest.raises(ValueError):
            f.recover(state, layer, opt, k, o)
