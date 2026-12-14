import pytest
import torch
import numpy as np
from types import SimpleNamespace
from test_stream_visible_training import fixture
from research import stream_visible_loop as g
from research import schedule_stream_visible as z
from research import stream_visible_training as h


def test_odd_sample_and_rank_equivalence():
    def fake(world, rank):
        w, reader, atlas, x, y = fixture()

        class Data:
            def pack(self, table, which, lane, part):
                ids, empty = table.half(which, lane)
                output = y[ids]
                if empty:
                    output[-1] = [z.plan.IGNORE, 0, 0, 0]
                return x[ids], output

        owner = SimpleNamespace(world=world, rank=rank, sum=lambda x: x)
        return g.Materials(owner, Data(), atlas, w, reader, w, h.optimizer(w, False), "fake")

    for count in [1, 2, 3]:
        _, _, _, x, y = fixture()
        ids = np.arange(count, dtype="<u4") % 2
        labels = y[ids]
        words = np.where(
            labels[:, :, 0] == 1, labels[:, :, 3] - labels[:, :, 2] + 1, labels[:, :, 0] != 5
        )
        n = (labels[:, :, 0] != 5).sum()
        plan = z.Schedule(
            ids,
            np.array([(0, count, 8, 4, 0, n, (x[ids] < z.data.PAD).sum(), words.sum())], dtype=z.ROW),
        )
        base, a, b = fake(1, 0), fake(2, 0), fake(2, 1)
        draws = [g.gradients(m, plan, 0, 1, g.rates(1, 10), amp=False) for m in [base, a, b]]
        assert torch.allclose(draws[0], draws[1] + draws[2])
        info = h.summary(draws[0][1:])
        g.check(info, plan.describe())
        for avg, left, right in zip(
            base.writer.parameters(), a.writer.parameters(), b.writer.parameters(), strict=True
        ):
            assert torch.allclose(avg.grad, (left.grad + right.grad) / 2, atol=2e-6, rtol=1e-5)
        prev = base.writer.choose.weight.detach().clone()
        t = g.update(base, plan, 0, 1, g.rates(1, 10), amp=False)
        assert not torch.equal(prev, base.writer.choose.weight)
        assert g.accumulated(base.owner, t, plan)["clip_before"] > 0


def test_rate_and_recount_guard():
    assert g.rates(3, 100) == g.BASE
    assert g.rates(1, 100)["page"] == pytest.approx(0.0001 / 3)
    assert g.rates(100, 100)["paint"] == pytest.approx(0.00008 * 0.08)
    with pytest.raises(ValueError):
        g.rates(0, 100)
    with pytest.raises(ArithmeticError):
        g.check(dict(observations=dict(valid=10, examples=2)), dict(actions=9, requests=2))


def test_recover(tmp_path, monkeypatch):
    from research import train_stream_visible as fit

    monkeypatch.setattr(fit, "HOME", tmp_path)
    monkeypatch.setattr(fit, "LAST", tmp_path / "receipt.json")
    writer, _, _, _, _ = fixture()
    m = SimpleNamespace(writer=writer, optimizer=h.optimizer(writer, False))
    start = fit.resume(m, "old", 9875)
    assert start["step"] == 0
    assert len(fit.digest(np.array([1, 2]))) == 64
    start["step"] = g.BACKUP
    watch = writer.choose.weight.detach().clone()
    for p in writer.parameters():
        p.grad = torch.ones_like(p)
    m.optimizer.step()
    fit.save(m, start)
    now = writer.choose.weight.detach().clone()
    assert not torch.equal(now, watch)
    m.optimizer.step()
    assert not torch.equal(writer.choose.weight, now)
    with pytest.raises(ValueError):
        fit.resume(m, "new", 9875)
    restored = fit.resume(m, "old", 9875)
    assert torch.equal(writer.choose.weight, now) and start == restored
    restored["step"] = 2 * g.BACKUP
    fit.save(m, restored)
    assert not fit.path(g.BACKUP).exists()
    file = fit.path(restored["step"]) / "checkpoint.pt"
    file.write_bytes(file.read_bytes() + b"bad")
    with pytest.raises(ValueError):
        fit.resume(m, "old", 9875)
    for n in (3, 511, 2048, 65844, 262144):
        a, b = fit.cutoffs(n)
        assert a[0] == 0 and a[-1] == b[-1] == n and b[0] >= 1
        assert all(k % g.PERIOD == 0 or k == n for k in a + b)
