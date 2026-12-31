"""Matched four-pass updates over the same owned visual intervals."""

from collections import defaultdict
import math

import numpy as np
from safetensors.torch import load_file
import torch

from equisymbol import numerical_vision as m
from equisymbol import number_places as numbers
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.phrase_system import load_part
from research.reading_windows import learning as original
from research.reading_transfer.batches import transfer

from . import course, study as s


def dependencies():
    return [
        *course.dependencies(),
        s.path("course"),
        s.R / "learning.py",
        s.R / "train.py",
        "research/reading_windows/learning.py",
        "research/reading_transfer/batches.py",
        "equisymbol/phrase_system.py",
        "tests/test_paragraph_arithmetic.py",
    ]


def initial(arm, device="cuda"):
    assert arm in s.ARMS
    paths = course.load_base()
    raw = load_file(str(course.state(paths, "state")))
    torch.manual_seed(s.SEED)
    reader = EvidenceReader(raw["base.book.codes"].shape[0], depth=12)
    load_part(reader, raw, prefix="base.")
    return (
        m.Reader(reader, order=arm == "order").to(device).train().requires_grad_(True)
    )


class Lesson(original.Lesson):
    """Reuse the exact field decoder, including the trained camera features."""

    def __init__(self, root, device="cuda"):
        path = root / "fields"
        with np.load(path / "index.npz", allow_pickle=False) as a:
            self.index = a["data"]
            self.pages = a["records"]
            self.labels = a["targets"]
        first = self.pages[:, 0]
        count = self.pages[:, 1]
        assert np.array_equal(first, np.cumsum(count) - count)
        assert int(count.sum()) == len(self.index)
        assert int(count.min()) >= 1 and int(count.max()) <= original.LIMIT
        self.maxcount = int(count.max())
        self.n = len(first)
        self.views = len(self.index)
        self.sizes = self.index[:, 1] + self.index[:, 2]
        self.addresses = self.index[:, 6]
        self.width = np.maximum.reduceat(self.sizes, first)
        self.groups = np.maximum.reduceat(self.addresses, first)
        # Each code word and each declared position belongs to exactly one row.
        assert self.pages.shape == (self.n, 5) and self.index.shape == (self.views, 7)
        assert (self.groups <= self.width + 6).all() and (
            self.width <= original.m.LIMIT
        ).all()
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
        self.run = transfer(path / "runs", "<i2", (self.views, 966), device)
        self.codes = transfer(path / "marks", "<i2", (-1, 3), device)
        assert self.codes.size(0) == int(self.sizes.sum())

        def tensor(x):
            return torch.from_numpy(x).to(device)

        self.bank = tensor(np.load(root / "bank.npy", allow_pickle=False))
        self.lookup = tensor(np.load(root / "geometry.npy", allow_pickle=False))
        self.idx = tensor(self.index.astype("i8"))
        self.target = tensor(self.labels.astype("i8"))
        self.lang = tensor(self.pages[:, 2].astype("i8"))
        self.shift = torch.arange(10, device=device)
        self.site = torch.arange(original.m.LIMIT, device=device)
        prior = (self.index[:, 4] - self.index[:, 3]) / self.pages[self.index[:, 5], 4]
        self.prior = tensor(np.log(prior).astype("f4"))
        with np.load(root / "numerals.npz", allow_pickle=False) as d:
            self.owner = tensor(d["view"].astype("i8"))
            self.first = tensor(d["first"].astype("i8"))
            self.last = tensor(d["last"].astype("i8"))
            self.rank = tensor(d["tags"])
            self.value = tensor(d["values"])
            self.y = tensor(d["targets"])
        assert self.y.shape == (self.n,)
        assert self.owner.shape == self.value.shape == (self.n, numbers.MAXIMUM)
        assert self.rank.shape == (*self.owner.shape, numbers.ORDER_DIM)
        assert self.maxcount <= 16

    def packet(self, step):
        (field, bounds), (_, members, targets, _) = self.read(step)
        ids = torch.as_tensor(step.documents, device=self.device, dtype=torch.long)

        def rows(x):
            return x.index_select(0, ids)

        amounts = rows(self.value)
        scene = m.Scene(
            members,
            rows(self.owner),
            rows(self.first),
            rows(self.last),
            rows(self.rank),
            amounts <= numbers.PERCENT,
        )
        return (field, bounds, scene), (targets, amounts, rows(self.y))


def arrange(pin, device="cuda"):
    doc = s.read("course", pin)
    assert doc["verified"]
    for key in doc["files"]:
        s.file(doc, key)
    lesson = Lesson(s.W / "train", device)
    plans = [lesson.plan(n) for n in range(course.EPOCHS)]
    fingerprint = [original.digest(p) for p in plans]
    tasks = [x for p in plans for x in p]
    assert len(tasks) > 0
    return (
        lesson,
        tasks,
        dict(
            steps=list(map(len, plans)),
            digest=fingerprint,
            cases=lesson.n,
            views=lesson.views,
            epochs=course.EPOCHS,
            packed_views=original.LIMIT,
            maximum_slots=lesson.maxcount,
            new_peak=4.0e-4,
            reader_peak=2.5e-5,
            seed=s.SEED,
        ),
    )


def optimizer(net):
    groups = defaultdict(list)
    for k, v in net.named_parameters():
        body = k.startswith("base.")
        decay = v.ndim >= 2 and not k.startswith(("base.book.", "base.sequence"))
        groups[body, decay].append(v)
    return torch.optim.AdamW(
        [
            dict(
                params=v,
                weight_decay=0.01 if decay else 0.0,
                peak=2.5e-5 if body else 4.0e-4,
            )
            for (body, decay), v in groups.items()
        ],
        eps=1.0e-8,
        betas=(0.9, 0.999),
        fused=True,
    )


def update(net, opt, lesson, step, i, total):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = g["peak"] * original.ramp(i, total)
    args, y = lesson.packet(step)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(*args)
    errors = m.objective(pred, args[2], *y)
    loss = errors.mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack(
        [
            errors.detach().sum(),
            errors.detach().amax(),
            norm,
            pred.log_kind[:, 0].detach().exp().sum(),
            pred.log_kind[:, 3:].detach().exp().sum(),
        ]
    )


def pilot(lesson, steps):
    first = steps[0]
    return [
        first,
        max(steps, key=lambda x: x.estimates[0]),
        max(steps, key=lambda x: x.estimates[1]),
        max(steps, key=lambda x: x.slots),
        lesson.batch([int(np.argmax(lesson.groups))]),
    ]


@torch.no_grad()
def verify_law(net, lesson, step):
    args, labels = lesson.packet(step)
    r = net.eval()(*args)
    loss = m.objective(r, args[2], *labels)
    assert torch.isfinite(loss).all() and loss.max() < 1000 and loss.min() > -1e-4
    kind = r.log_kind.double().exp()
    error = abs(kind.sum(1) - 1)
    coverage = r.log_quote.double().exp().sum(1)
    plan = args[2].page
    quote = (r.log_view.double().exp() * coverage[plan.clamp_min(0)]).sum(1)
    total = quote * kind[:, 0]
    for j, p in enumerate(r[3:], 1):
        total += kind[:, j] * p.double().exp().sum(1)
    drift = max(float(error.max()), float((total - 1).abs().max()))
    assert drift < 1.0e-5 and math.isfinite(drift)
    net.train()
    return drift
