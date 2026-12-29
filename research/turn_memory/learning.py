"""Matched training budgets and chronological packing, with detached history."""

from collections import defaultdict
from dataclasses import dataclass
import random

import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol import turn_attention as attn, window_reader as m
from research.reading_windows import build, learning as source
from research.reading_transfer.batches import transfer

from . import study as s, course
from .study import c

EPOCHS = 3
MAX_VIEWS = source.LIMIT
RELEASE = "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8"
ROOT = s.old.W
STATE = ROOT / "joint.safetensors"


def dependencies():
    registered = c.read(ROOT / "release.json", RELEASE)
    return [
        *course.files(),
        s.path("course"),
        s.R / "learning.py",
        s.R / "train.py",
        s.old.R / "learning.py",
        s.old.R / "train.py",
        "research/reading_transfer/batches.py",
        "radial/stream_image_pointer.py",
        "equisymbol/evidence_reader.py",
        "equisymbol/geometry_system.py",
        "equisymbol/turn_attention.py",
        "tests/test_turn_attention.py",
        "tests/test_turn_lessons.py",
        "tests/test_turn_order.py",
        ROOT / "release.json",
        c.check(STATE, registered["arms"]["joint"]["state"]),
    ]


def initial(device):
    # Only the new projections use the generator, following the full parent restore.
    files, _ = build.dependency()
    vocab = c.read(files["phrases"])
    parent = source.reconstruct(len(vocab["scores"]), load_file(str(files["reader"])))
    torch.manual_seed(s.SEED)
    model = attn.Network(parent)
    state = load_file(str(STATE))
    none, unknown = model.load_state_dict(state, strict=False)
    assert not unknown and set(none) == {
        k for k in model.state_dict() if k.startswith(("locate.", "extend."))
    }
    assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items())
    return model.to(device).requires_grad_(True).train()


@dataclass(frozen=True)
class Block:
    batch: source.Batch
    skip: int

    @property
    def live(self):
        return self.batch.documents[self.skip :]

    def stamp(self):
        ids = self.batch.documents
        return bytes((len(ids), self.skip)) + ids.astype("<i4", copy=False).tobytes()


def schedules(turn, budget, epoch):
    if len(turn) != len(budget) or not len(turn) or turn[0] != 0:
        raise ValueError("No complete chronology")
    if not np.all((turn[1:] == 0) | (turn[1:] == turn[:-1] + 1)):
        raise ValueError("Skipped predecessor")
    if np.min(budget) <= 0 or 2 * np.max(budget) > MAX_VIEWS:
        raise ValueError("Need room for at least two turns")
    first = np.flatnonzero(turn == 0).tolist()
    ids = list(zip(first, first[1:] + [len(turn)], strict=True))
    random.Random(s.SEED + epoch).shuffle(ids)
    queue = []
    skip = used = 0
    for left, right in ids:
        for j in range(left, right):
            cost = int(budget[j])
            if used + cost > MAX_VIEWS:
                yield queue, skip
                skip = int(j > left)
                queue = [j - 1] if skip else []
                used = int(budget[j - 1]) if skip else 0
            queue.append(j)
            used += cost
    if queue:
        yield queue, skip


class Lesson(source.Lesson):
    def __init__(self, record, arm, device="cuda"):
        assert arm in s.ARMS
        root = course.BAG
        src = "words" if arm == "motion" else arm
        path = root / src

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
        assert int(count.min()) >= 1 and int(count.max()) <= MAX_VIEWS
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
        self.prior = tensor(np.log(prior).astype("f4"))

        self.turns = np.load(file(root / "labels.npy"), allow_pickle=False)
        self.gold = tensor(self.turns[:, 1:].astype("i8"))
        with np.load(file(root / "words/index.npz"), allow_pickle=False) as extra:
            other = extra["records"]
        self.budget = other[:, 1]
        assert self.turns.shape == (self.n, 5) and np.all(self.budget >= count)
        assert np.array_equal(other[:, 4], self.pages[:, 4])
        # Prefix of the owned counts gives the global start. Convert back to
        # the view origin by subtracting its local ownership offset.
        previous = np.cumsum(self.index[:, 4] - self.index[:, 3]) - (
            self.index[:, 4] - self.index[:, 3]
        )
        self.base = tensor(
            (previous - previous[first][self.index[:, 5]] - self.index[:, 3]).astype(
                "i8"
            )
        )
        self.edges = torch.tensor(attn.BREAKS, device=device)
        self.full = torch.arange(m.PAGE, device=device)

    def plan(self, epoch):
        steps = [
            Block(self.batch(q), skip)
            for q, skip in schedules(self.turns[:, 0], self.budget, epoch)
        ]
        assert np.array_equal(
            np.sort(np.concatenate([x.live for x in steps])), np.arange(self.n)
        )
        return steps

    def bring(self, step):
        batch = step.batch
        features, y = self.read(batch)
        rows = batch.documents
        sizes = self.pages[rows, 4]
        count = self.pages[rows, 1]
        owner = np.repeat(np.arange(len(rows)), count)
        source = self.turns[rows, 0]
        # An attention-only row at the start of a batch has no incoming state.
        prev = np.where(source > 0, np.arange(len(rows)) - 1, -1)
        assert (source[step.skip] > 0) == bool(step.skip)
        assert np.all(
            (source[1:] == 0)
            | ((rows[1:] == rows[:-1] + 1) & (sizes[1:] == sizes[:-1]))
        )
        dims = [len(owner), len(prev), len(rows), len(sizes), len(batch.windows)]
        arr = np.concatenate([owner, prev, rows, sizes, batch.windows])
        owner, prev, ids, n, win = torch.as_tensor(
            arr, dtype=torch.long, device=self.device
        ).split(dims)
        order = attn.Order(
            owner,
            prev,
            self.base.index_select(0, win),
            n,
            self.full[: int(max(sizes))],
            self.edges,
        )
        labels = self.gold.index_select(0, ids)
        return features, y, order, labels


def optimizer(model):
    groups = defaultdict(list)
    for name, v in model.named_parameters():
        peak = (
            2e-5
            if name.startswith("base.")
            else 2e-4
            if name.startswith("decision.")
            else 5e-4
        )
        decay = v.ndim >= 2 and not name.startswith(("base.book.", "base.sequence"))
        groups[peak, decay].append(v)
    return torch.optim.AdamW(
        [
            dict(params=v, peak=p, weight_decay=0.01 if d else 0.0)
            for (p, d), v in groups.items()
        ],
        eps=1e-8,
        betas=(0.9, 0.999),
        fused=True,
    )


def update(net, opt, lesson, step, i, total, arm):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = source.ramp(i, total) * g["peak"]
    features, y, order, labels = lesson.bring(step)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = net(*features)
    items = attn.objective(values, order, y, labels, arm == "motion")[step.skip :]
    nll, focus, ll = items.sum(0).unbind(0)
    loss = (nll + 0.25 * focus + 0.05 * ll) / 12
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack((nll.detach(), focus.detach(), ll.detach(), norm, loss.detach()))
