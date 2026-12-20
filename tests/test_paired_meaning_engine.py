"""Loss, state and continuation boundaries with a small, private-data-free ledger."""

from copy import deepcopy
from types import SimpleNamespace as Bag

import numpy as np
import pytest
import torch
from torch import nn
from research.paired_meaning import train as t
from research.paired_meaning import engine as e


class Ink:
    place = "cpu"

    def __init__(self):
        self.lookup = torch.zeros(t.c.data.END + 1, dtype=torch.int32)
        self.lookup[:96] = torch.arange(96)
        self.ink = torch.rand(96, 384)

    def views(self, slots, mode, rng):
        assert mode == "print"
        return self.ink[slots]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.page = nn.Linear(384, 256)
        self.decoder = nn.Linear(256, 3)
        self.paint = nn.Linear(3, 2)

    def encode(self, x, r):
        return Bag(visible=self.page(x), cells=r == e.learn.pen.CELL)


def fixture(monkeypatch):
    torch.manual_seed(5027)
    counts = np.array([9, 7, 1, 11])
    batch = np.zeros(4, dtype=t.c.sched.ROW)
    batch["p"] = np.r_[0, np.cumsum(counts)[:-1]]
    batch["n"] = counts
    batch["active"] = 2 * counts
    plan = t.c.sched.Schedule(np.arange(counts.sum(), dtype="<u4"), batch)
    extra = np.zeros(4, dtype=t.c.EXTRA)
    extra["target"][:3] = 8
    meta = np.zeros(counts.sum(), dtype=t.c.data.ITEM)
    meta["t"] = 4
    meta["s"] = 8
    meta["row"] = np.arange(len(meta))

    def gather(tokens, rows, s, n):
        y = np.full((len(rows), n), t.c.data.END, dtype="<i4")
        y[:, :3] = rows["row"][:, None] + np.array([15, 6, 28])
        return None, y

    reader = Bag(archive=Bag(gather=gather), tokens=None)
    env = Bag(
        plan=plan,
        archive=Bag(reader=reader, pages={"fit": meta}),
        views=Ink(),
        device="cpu",
    )

    def sample(data, k, lane):
        ids, ghost = data.plan.half(k, lane)
        x = np.zeros((len(ids), 8), dtype="<i4")
        x[:, :3] = ids[:, None] + np.array([29, 17, 43])
        x[:, 3:] = t.c.data.PAD
        pixels, roles = e.print_field(data.views, x)
        return (
            Bag(pixels=pixels, roles=roles),
            None,
            range(len(ids) - int(ghost)),
            2 * (len(ids) - int(ghost)),
        )

    def guided(item, teacher, tutor, b, index, truth, rng):
        out = item.encode(b.pixels, b.roles)
        hard = item.paint(item.decoder(out.visible[: len(truth)])).square().sum()
        with pytest.raises(RuntimeError, match="Repeated"):
            item.encode(b.pixels, b.roles)
        return hard, torch.stack([hard.detach()] * 4)

    monkeypatch.setattr(e.student, "sample", sample)
    monkeypatch.setattr(e.student, "guided_loss", guided)
    net = Net()
    teacher = Net().requires_grad_(False).eval()
    probe = t.aux.Predictor()

    def actor(mode):
        w = e.Student.__new__(e.Student)
        w.net, w.probe = deepcopy(net), deepcopy(probe)
        w.trainable = nn.ModuleDict(dict(writer=w.net, predictor=w.probe))
        w.mode, w.teacher, w.tutor = mode, teacher, None
        w.data, w.extra = env, extra
        w.opt = e.optimizer(w.trainable)
        return w

    return actor


def test_frames_and_inverse():
    q = t.c.data
    end = q.END
    x = np.array([[48, end, q.PAD], [50, 55, end]], dtype="<i4")
    lengths = np.array([2, 3])
    f = e.frame(x, lengths, 8)
    assert f[0].tolist() == [end + 1, end + 2, 48, end, end + 3, q.PAD, q.PAD, q.PAD]
    assert f[1].tolist() == [end + 1, end + 2, 50, 55, end, end + 3, q.PAD, q.PAD]
    for k, v in enumerate([end, 41, 45]):
        bad = x.copy()
        bad[0, k] = v
        with pytest.raises(ValueError):
            e.frame(bad, lengths, 8)
    with pytest.raises(ValueError):
        e.frame(x, lengths, 4)
    # Exactly the ordinary training input, with no feedback from answer actions.
    view = Ink()
    want = e.learn.observe(
        f, np.zeros((2, 1, 4), dtype="<i4"), view, 1, mode="print", training=False
    )
    pixels, roles = e.print_field(view, f)
    assert torch.equal(want.pixels, pixels) and torch.equal(want.roles, roles)
    assert roles[1].tolist() == [2, 3, 0, 0, 1, 4, 16, 16]


def test_step(monkeypatch):
    actor = fixture(monkeypatch)
    practice, mean, order = [actor(m) for m in e.aux.MODES]
    control = actor("practice")
    control.extra = control.extra.copy()
    control.extra["target"] = 0
    with pytest.raises(ValueError):
        e.reference(order.data, 1, 1, 8)
    changes = [v.update(0, audit=True) for v in (practice, mean, order, control)]
    for v, a, d, n, checks in changes:
        assert (a, d) == (18, 9)
        assert n in (9, 0)
        assert len(checks) == (2 if n else 0)
        assert v[-2] > 0 and bool(v[-1] > 0) == bool(n)
    assert changes[0][-1][0]["source_gradient"] == 0
    assert changes[1][-1][0]["source_gradient"] > 0
    assert changes[2][-1][0]["source_gradient"] > 0
    for key, v in control.net.state_dict().items():
        assert torch.equal(v, practice.net.state_dict()[key])
    assert e.student.src.state_hash(mean.net) != e.student.src.state_hash(practice.net)
    assert e.student.src.state_hash(order.net) != e.student.src.state_hash(mean.net)
    assert e.student.src.state_hash(practice.probe) == e.student.src.state_hash(
        order.probe
    )
    assert all(p.grad is None for p in order.teacher.parameters())
    assert changes[1][0][7] == 9 and changes[1][0][5] == changes[1][0][6] == 0


@pytest.mark.parametrize("mode", e.aux.MODES)
def test_resume(monkeypatch, tmp_path, mode):
    actor = fixture(monkeypatch)
    w = actor(mode)
    rows = []
    auth = {"arm": mode, "initial": "common"}

    def step(k):
        v, a, d, n, _ = w.update(k)
        assert n == [9, 4, 0, 0][k]
        return t.summarize([v], (a, d, n), k + 1, 1.0)

    rows.append(step(0))
    cursor = t.common.save(w.trainable, w.opt, tmp_path, auth, dict(done=1, curve=rows))
    before = step(1)
    goal = e.student.src.state_hash(w.trainable)
    w = actor(mode)
    with pytest.raises(ValueError):
        t.common.restore(w.trainable, w.opt, tmp_path, auth, "wrong")
    t.common.restore(w.trainable, w.opt, tmp_path, auth, cursor)
    assert step(1) == before and e.student.src.state_hash(w.trainable) == goal
    rows.append(before)
    rows.extend([step(2), step(3)])
    profile = dict(schedule=w.data.plan.describe(), audit=dict(compared=13))
    monkeypatch.setattr(t, "read", lambda _: profile)
    stats = t.verify_totals(rows, w.data.plan, w.extra, mode)
    assert stats["predictor_steps"] == 2 and stats["requests"] == 28
    assert stats["active"] == 56 and stats["draws"] == 28
    rows[-1]["compared"] = 7
    with pytest.raises(AssertionError):
        t.verify_totals(rows, w.data.plan, w.extra, mode)


def test_schedule_and_source_closure():
    assert e.factor(1, 100) == pytest.approx(1 / 3)
    assert e.factor(3, 100) == pytest.approx(1)
    assert e.factor(100, 100) == pytest.approx(0.08)
    with pytest.raises(ValueError):
        e.factor(0, 100)
    for f in (*t.c.CHECK, *e.CODE):
        assert len(t.sha(f)) == 64
    assert t.sha(t.c.PLAN) == t.c.PROTOCOL
