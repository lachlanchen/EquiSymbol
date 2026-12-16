"""Run the actual scoring, start, stop, transfer, and optimization paths on CPU."""

from copy import deepcopy
from types import SimpleNamespace
from hashlib import sha256

import numpy as np
import pytest
import torch
from torch import nn

from radial import stream_visible_reply as pen
from radial.stream_folio import Folio
from radial import stream_written_page as page
from equisymbol import quotation as qr
from research.glyph_law.quotation import data, objective as obj, prepare, trial


def tiny():
    torch.manual_seed(8125947)
    return pen.Writer(
        pen.Configuration(
            pen.Page(depth=1, channels=16, heads=2, hidden=64, restore=32),
            depth=2,
            width=48,
            hidden=128,
            heads=3,
            pointer=32,
            groups=12,
            distance=3,
        )
    ).eval()


def material():
    r = data.Lesson("zh", "same", ("1",), ("4",), ("Q", "V"), "xyzc", ("x", "z"), ("q1", "q2"), (1, 2))
    repeated = data.Lesson("zh", "repeat", ("2",), ("4",), ("V",), "cccc", ("cc",), ("q3",))

    class Demo:
        lookup = {}
        map = {}
        values = []
        fallback = 0

        def index(self, k):
            if k not in self.map:
                self.map[k] = len(self.map)
                self.values.append(k)
            return self.map[k]

        def digest(self):
            return "unregistered"

    raw, counts = prepare.pack([r, repeated], Demo())
    evidence = dict(**counts, sources="private digest", pages="page digest")
    assert sum(evidence["groups"].values()) == 2
    b = obj.Packed.__new__(obj.Packed)
    b.device = torch.device("cpu")
    b.encoded = torch.from_numpy(raw["positions"])
    b.rows = raw["rows"]
    b.targets = raw["targets"]
    b.aligned = raw["aligned"]
    b.index = torch.arange(data.PLATE)
    b.repeats = torch.arange(b.rows[:, 3].max())
    b.table = torch.randn(len(raw["dictionary"]), pen.EYE)
    b.book = torch.from_numpy(b.rows)
    b.ranges = torch.from_numpy(b.targets).long()
    b.sections = {}
    b.plans = {}
    for arm in data.ARMS:
        b.sections[arm], b.plans[arm] = obj.plan(b.aligned, b.rows, arm)
    return b


def test_plan_keeps_real_order():
    b = material()
    p, s = b.plans.values()
    assert p["padded"] == s["padded"]
    assert p["paired"] == s["paired"] and p["order"] != s["order"]
    assert p["updates"] == 9 and p["questions"] == 21
    assert obj.rate(1, 9) == 0.0003
    assert obj.rate(9, 9) == pytest.approx(0.00003)
    many = np.asarray([[i, i] for i in range(513)])
    lengths = np.repeat([900, 1500, 55], 171)
    schedule = obj.course(many, lengths, "switch")
    assert sum(len(a) for _, a in schedule) == 3 * len(lengths)
    for width, a in schedule:
        assert width % 4 == 0 and 0 < width * len(a) <= 16384 and len(a) <= 32
        assert max(lengths[list(a)]) <= width


@pytest.mark.parametrize("arm", data.ARMS)
def test_unchanged_state_and_conditional_loss(arm):
    net = tiny()
    sample = material()
    new = obj.Learner(SimpleNamespace(model=net), sample, arm)
    old = obj.conditioned(net)
    probe = trial.independent(net, sample)
    assert probe["counts"] == [1, 3] and probe["nll_max"] < 1e-4
    mem, h, _ = sample.before(net, new.plan[0])
    scores0 = net.verbs(mem, h).detach()
    # Both cells, all endpoints, and the entire update use the real writer.
    digest = obj.src.state_hash(net)
    for i in range(len(new.plan)):
        assert torch.isfinite(new.update(i)).all()
    assert obj.conditioned(net) == old
    assert obj.src.state_hash(net) != digest
    assert all((name in new.params) == (p.grad is not None) for name, p in net.named_parameters())
    mem2, h2, _ = sample.before(net, new.plan[0])
    assert torch.equal(scores0, net.verbs(mem2, h2)) and torch.equal(h, h2)
    assert not torch.equal(mem2.start, mem.start)


def test_portable_update_and_restore(tmp_path, monkeypatch):
    def wrap():
        return SimpleNamespace(
            writer=SimpleNamespace(
                digest="b4" * 32,
                device="cpu",
                writer=SimpleNamespace(model=tiny(), camera=nn.Identity()),
            )
        )

    a, b = wrap(), wrap()
    old = deepcopy(a.writer.writer.model)
    coach = qr.Trainer(a)

    def measured(camera, cells, holes):
        x = torch.tensor([page.read_bytes(v)[0] for v in cells.cells], dtype=torch.float32)
        return x[:, None].expand(-1, pen.EYE).contiguous() / 255

    monkeypatch.setattr(page.visual, "optical", measured)

    def folio(t):
        return Folio(tuple(page.square(bytes([v]) * 256) for v in t))

    lessons = [qr.Quotation(folio([3]), folio([1, 2, 1]), folio([1]))]
    assert coach.step(lessons) > 0
    patch = coach.export()
    address = tmp_path / "small.safetensors"
    address.write_bytes(patch)
    pin = sha256(patch).hexdigest()
    assert qr.attach(b, address, pin) is b
    assert obj.src.state_hash(coach.net) == obj.src.state_hash(b.writer.writer.model)
    assert obj.conditioned(old) == obj.conditioned(coach.net)
    with pytest.raises(ValueError, match="fresh"):
        qr.attach(b, address, pin)
