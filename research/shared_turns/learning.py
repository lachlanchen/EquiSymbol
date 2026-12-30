"""Two full passes over the same five datasets, with immutable visual lessons."""

from collections import Counter
from dataclasses import dataclass
import random
import numpy as np
import torch

from equisymbol import shared_turns as model
from research.turn_memory import learning as l, train as prior
from research.reading_windows import learning as source
from research.reading_windows.learning import LIMIT, transfer, m
from . import course, study as s

from .study import c

EPOCHS = 2


def dependencies():
    return [
        *l.dependencies(),
        *course.dependencies(),
        s.path("course"),
        s.R / "learning.py",
        s.R / "train.py",
        "equisymbol/page_reflow.py",
        "equisymbol/shared_turns.py",
        "equisymbol/turn_reader.py",
        "tests/test_shared_turns.py",
    ]


class Articles(source.Lesson):
    """The original layout with a different question index and explicit reject tags."""

    def __init__(self, record, device="cuda"):
        root = course.ROOT
        path = root / "train"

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
        self.prior = tensor(np.log(prior).astype("f4"))

        decline = np.load(file(root / "unanswerable.npy"), allow_pickle=False)
        assert np.array_equal(
            decline, np.maximum.reduceat(self.labels.max(1), first) < 0
        )
        table = np.full((self.n, 4), -1, dtype="i8")
        table[:, 3] = 2
        table[decline, 2] = -2
        self.categories = table
        self.gold = tensor(table)

    def bring(self, step):
        batch = step.batch
        assert step.skip == 0
        features, y = self.read(batch)
        index = torch.as_tensor(batch.documents, device=self.device, dtype=torch.int64)
        return features, y, None, self.gold.index_select(0, index)


@dataclass(frozen=True)
class Mixed:
    part: int
    block: l.Block

    def stamp(self):
        return bytes([self.part]) + self.block.stamp() + self.block.batch.stamp()


def combine(dialogue, article, epoch):
    turns = dialogue.plan(epoch)
    other = article.plan(epoch)
    steps = [Mixed(0, z) for z in turns] + [Mixed(1, l.Block(z, 0)) for z in other]
    random.Random(s.SEED + epoch).shuffle(steps)
    for j, study in enumerate((dialogue, article)):
        scan = np.concatenate([v.block.live for v in steps if v.part == j])
        assert np.array_equal(np.sort(scan), np.arange(study.n))
    assert all(0 < len(v.block.batch.windows) <= LIMIT for v in steps)
    return steps


def arrange(pin):
    data = s.read("course", pin)
    assert data["verified"]
    c.verify(data["files"])
    voices = l.s.read("course", data["voices"])
    assert voices["verified"] and voices["lock"] == s.CENSUS
    c.verify(voices["files"])
    a = l.Lesson(voices, "words")
    b = Articles(data)
    assert (a.n, b.n) == (107434, 162549)
    assert int((a.turns[:, 3] == s.UNKNOWN).sum()) == 1369
    assert int((b.categories[:, 2] == -2).sum()) == 43253
    plans = [combine(a, b, j) for j in range(EPOCHS)]
    orders = [source.digest(v) for v in plans]
    assert len(set(orders)) == len(plans)
    full = [z for plan in plans for z in plan]
    config = dict(
        order=orders,
        updates=len(full),
        steps=list(map(len, plans)),
        n=[a.n, b.n],
        turns=sum(len(x.block.live) for x in full),
        windows=sum(len(x.block.batch.windows) for x in full),
        recomputed=sum(x.block.skip for x in full),
        updates_by_part=dict(Counter(str(x.part) for x in full)),
        largest=max(len(x.block.batch.windows) for x in full),
    )
    assert config["turns"] == EPOCHS * (a.n + b.n)
    return (a, b), full, config


def validate(lessons, steps):
    valid = []
    for k, lesson in enumerate(lessons):
        subset = [z for z in steps if z.part == k]
        peak = prior.previous.sample(lesson, [z.block.batch for z in subset])
        if k == 0:
            peak.append(next(i for i, z in enumerate(subset) if z.block.skip))
            peak.append(
                next(
                    i
                    for i, z in enumerate(subset)
                    if s.UNKNOWN in lesson.turns[z.block.live, 3]
                )
            )
        else:
            peak.append(
                next(
                    i
                    for i, z in enumerate(subset)
                    if -2 in lesson.categories[z.block.live, 2]
                )
            )
        for i in dict.fromkeys(peak):
            z = subset[i]
            matches = prior.previous.verify(lesson, z.block.batch)
            _, _, _, gold = lesson.bring(z.block)
            target = lesson.categories if k else lesson.turns[:, 1:]
            docs = z.block.batch.documents
            assert np.array_equal(gold.cpu().numpy(), target[docs])
            valid.append(
                (
                    z,
                    dict(
                        part=k,
                        index=i,
                        sites=matches,
                        turns=len(docs),
                        missing=int(
                            (target[z.block.live, 2] == (-2 if k else s.UNKNOWN)).sum()
                        ),
                    ),
                )
            )
    return valid


def update(net, opt, lessons, step, i, total, shared):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = source.ramp(i, total) * group["peak"]
    batch = step.block
    features, y, order, labels = lessons[step.part].bring(batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        visual = net(*features)
    outcome = model.objective(visual, y, labels, order=order, shared=shared)[
        batch.skip :
    ]
    answer, place, script = outcome.sum(0).unbind(0)
    loss = (answer + 0.25 * place + 0.05 * script) / 12
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack(
        (answer.detach(), place.detach(), script.detach(), norm, loss.detach())
    )
