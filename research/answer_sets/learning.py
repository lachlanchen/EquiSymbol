"""Keep every occurrence tied to the same request through length packing."""

import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol import window_reader as m
from equisymbol.set_reading import set_loss
from research.reading_transfer.batches import transfer
from research.reading_windows import learning as original
from . import course, study as s
from .study import c

EPOCHS = 4
LIMIT = original.LIMIT
signature = original.signature
make_opt = original.make_opt
digest = original.digest
ramp = original.ramp


def files():
    return [
        *course.files(),
        *original.files(),
        s.path("course"),
        s.R / "learning.py",
        s.old.R / "train.py",
        s.old.path("joint"),
        s.old.W / "joint.safetensors",
        "equisymbol/set_reading.py",
        "tests/test_set_reading.py",
    ]


def init(device):
    net = original.init("cpu")
    record = s.old.read("joint", s.PARENT)
    stored = load_file(str(s.old.file(record, "joint.safetensors")))
    net.load_state_dict(stored, strict=True)
    assert signature(net) == record["terminal"]
    torch.manual_seed(s.SEED)
    return net.to(device).train().requires_grad_(True)


class Lesson(original.Lesson):
    def __init__(self, record, arm, device="cuda"):
        assert arm == "train"
        root = course.BAG
        path = root / arm

        def file(p):
            return c.check(p, record["files"][str(p)])

        with np.load(file(path / "index.npz"), allow_pickle=False) as a:
            self.index = a["data"]
            self.pages = a["records"]
            self.labels = a["targets"]
        first = self.pages[:, 0]
        count = self.pages[:, 1]
        assert np.array_equal(first, np.cumsum(count) - count)
        assert int(count.sum()) == len(self.index)
        assert int(count.min()) >= 1 and int(count.max()) <= LIMIT
        self.maxcount = int(count.max())
        self.n = len(first)
        self.views = len(self.index)
        self.sizes = self.index[:, 1] + self.index[:, 2]
        self.addresses = self.index[:, 6]
        self.width = np.maximum.reduceat(self.sizes, first)
        self.groups = np.maximum.reduceat(self.addresses, first)
        # Each code word and each declared position belongs to exactly one row.
        assert self.pages.shape == (self.n, 5) and self.index.shape == (self.views, 7)
        assert (self.groups <= self.width + 6).all() and (self.width <= m.LIMIT).all()
        assert np.array_equal(self.index[:, 5], np.repeat(np.arange(self.n), count))
        assert np.array_equal(
            self.pages[:, 4],
            np.add.reduceat(self.index[:, 4] - self.index[:, 3], first),
        )
        slot = np.arange(self.maxcount)
        members = first[:, None] + slot
        members[slot[None, :] >= count[:, None]] = -1
        self.offset = members
        self.device = device
        self.run = transfer(file(path / "runs"), "<i2", (self.views, 966), device)
        self.codes = transfer(file(path / "marks"), "<i2", (-1, 3), device)
        assert self.codes.size(0) == int(self.sizes.sum())

        def tensor(x):
            return torch.from_numpy(x).to(device)

        self.bank = tensor(np.load(file(root / "bank.npy"), allow_pickle=False))
        self.lookup = tensor(np.load(file(root / "geometry.npy"), allow_pickle=False))
        self.idx = tensor(self.index.astype("i8"))
        self.target = tensor(self.labels.astype("i8"))
        self.lang = tensor(self.pages[:, 2].astype("i8"))
        self.shift = torch.arange(10, device=device)
        self.site = torch.arange(m.LIMIT, device=device)
        prior = (self.index[:, 4] - self.index[:, 3]) / self.pages[self.index[:, 5], 4]
        assert np.allclose(np.add.reduceat(prior, first), 1, rtol=1e-12)
        self.prior = tensor(np.log(prior))
        with np.load(file(root / "identities.npz"), allow_pickle=False) as f:
            self.mode = {k: tensor(f[k].astype("i8")) for k in s.ARMS}
            self.maximum = int(f["limit"])
        assert all(x.shape == self.target.shape for x in self.mode.values())
        assert int((self.mode["first"] >= 0).sum()) == record["details"]["items"]
        assert torch.equal(self.mode["pooled"] >= 0, self.target >= 0)


def inputs(pin):
    receipt = s.read("course", pin)
    assert receipt["verified"] and receipt["roster"] == course.LOCK
    c.verify(receipt["files"])
    lesson = Lesson(receipt, "train")
    batches = [lesson.plan(k) for k in range(EPOCHS)]
    hashes = [digest(epoch) for epoch in batches]
    steps = [a for epoch in batches for a in epoch]
    assert len(hashes) == len(set(hashes)) == EPOCHS
    desc = dict(
        plans=hashes,
        updates=len(steps),
        steps=list(map(len, batches)),
        samples=lesson.n * EPOCHS,
        views=lesson.views * EPOCHS,
        marks=receipt["counts"]["train"]["marks"] * EPOCHS,
        padded=list(map(int, np.sum([r.estimates for r in steps], 0))),
        largest=max(len(t.windows) for t in steps),
        longest=max(t.slots for t in steps),
        maximum=lesson.maximum,
    )
    print("course", desc, flush=True)
    return receipt, lesson, steps, desc


def update(net, opt, lesson, step, i, total, arm):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = ramp(i, total) * g["peak"]
    features, (prior, members, target, lang) = lesson.read(step)
    v = torch.as_tensor(step.windows, dtype=torch.long, device=lesson.device)
    groups = lesson.mode[arm].index_select(0, v)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = net(*features)
    nll, ll = set_loss(output, prior, members, target, groups, lesson.maximum, lang)
    loss = (nll + 0.05 * ll).sum() / 16
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack([nll.detach().sum(), ll.detach().sum(), norm, loss.detach()])
