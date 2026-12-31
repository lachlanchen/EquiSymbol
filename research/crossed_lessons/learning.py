"""Schedule the two versions on the same documents, in the same batches."""

from hashlib import sha256
import random
from collections import defaultdict

import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol import addressed_reader as law
from equisymbol import number_places as g
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.responsive_page import assets
from research.answer_address import learning as prior
from research.answer_address.learning import Task, old
from research.answer_bridge import learning as bridge
from research.reading_transfer.batches import transfer
from research.reading_windows.learning import LIMIT, m
from research.return_value import learning as incoming

from . import course
from . import study as s
from .study import c


def initial(device="cuda"):
    torch.manual_seed(s.SEED)
    meta, paths = assets(s.PARENT, s.PIN)
    weights = load_file(str(paths["state"]))
    net = law.Reader(
        EvidenceReader(weights["base.book.codes"].shape[0], depth=12),
        addressed=meta["policy"] == "address",
    )
    net.load_state_dict(weights, strict=True)
    assert sum(p.numel() for p in net.parameters()) == meta["trainable"] == 26678215
    return net.train().to(device).requires_grad_(True)


def optimizer(net):
    opt = incoming.optimizer(net)
    for group in opt.param_groups:
        group["peak"] *= 0.25
    return opt


class Books(prior.Books):
    """Reuse the frozen article packer, with paired rows sharing an actual receiver."""

    def __init__(self, doc, part, device="cuda"):
        root = course.ROOT
        path = root / part

        def file(p):
            return s.file(doc, str(p.relative_to(s.W)))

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
        with np.load(file(root / (part + ".npz")), allow_pickle=False) as v:

            def expanded(k):
                return tensor(v[k].astype("i8"))

            self.owner = expanded("view")
            self.first = expanded("first")
            self.last = expanded("last")
            self.values = expanded("values")
            self.none = expanded("absent").bool()
        assert (
            self.values.shape == (self.n, g.MAXIMUM)
            and self.maxcount <= 16
            and not self.none.any()
        )
        self.placeholders = torch.zeros((1, g.MAXIMUM, g.ORDER_DIM), device=device)
        self.competitors = None
        if part in (course.TOGETHER, course.CROSSED):
            self.competitors = tensor(
                np.load(file(path / "contrast.npy"), allow_pickle=False).astype("i8")
            )
            assert self.competitors.size(0) == self.views

    def members(self, epoch, alternative=None):
        group = 1 if self.competitors is None else 2
        assert self.n % group == 0
        books = (self,) if alternative is None else (self, alternative)
        assert all(z.n == self.n for z in books)
        rng = random.Random(s.SEED + epoch)
        blocks = defaultdict(list)
        for i in range(0, self.n, group):
            pair = slice(i, i + group)
            width = max(int(z.width[pair].max()) for z in books)
            types = max(int(z.groups[pair].max()) for z in books)
            blocks[((width - 1) // 128, (types - 1) // 64)].append(i)
        for starts in blocks.values():
            rng.shuffle(starts)
        out = []
        for starts in blocks.values():
            rows = []
            total = 0
            for j in starts:
                n = max(int(z.pages[j : j + group, 1].sum()) for z in books)
                assert n <= LIMIT
                if total + n > LIMIT:
                    out.append(rows)
                    rows = []
                    total = 0
                rows.extend(range(j, j + group))
                total += n
            if rows:
                out.append(rows)
        rng.shuffle(out)
        assert np.array_equal(np.sort(np.concatenate(out)), np.arange(self.n))
        return out


def common(steps):
    h = sha256()
    for z in steps:
        h.update(
            np.asarray(
                [z.part, len(z.batch.documents), *z.batch.documents], dtype="<i4"
            ).tobytes()
        )
    return h.hexdigest()


def matched(books, steps):
    """Parts 5 and 6 are the two presentations of every pair on B."""
    alone, plain, cross = books[4:]
    assert alone.n == 2 * plain.n == 2 * cross.n and s.EPOCHS == 2
    rng = random.Random(s.SEED)
    plan = [(v, v) for v in rng.sample(steps, len(steps) // 5)]
    for epoch in range(2):
        for rows in alone.members(epoch):
            item = Task(4, alone.batch(rows))
            plan.append((item, item))
        for rows in plain.members(epoch, cross):
            a = Task(5 + epoch, plain.batch(rows))
            b = Task(6, cross.batch(rows)) if epoch else a
            assert max(len(a.batch.windows), len(b.batch.windows)) <= LIMIT
            plan.append((a, b))
    rng.shuffle(plan)
    out = {}
    for j, arm in enumerate(s.FITS):
        ordered = [xy[j] for xy in plan]
        stream = (*books[:6], (plain, cross)[j])
        for k in range(4, 7):
            seq = [z.batch for z in ordered if z.part == k]
            book = stream[k]
            assert np.array_equal(
                np.sort(np.concatenate([x.windows for x in seq])),
                np.repeat(np.arange(book.views), 2 if k == 4 else 1),
            )
        out[arm] = (stream, ordered)
    assert len({common(seq) for stream, seq in out.values()}) == 1
    return out


def schedule(pin, arm):
    doc = s.read("course", pin)
    assert doc["verified"]
    for k in doc["files"]:
        s.file(doc, k)
    base, steps, source = incoming.schedule(s.REHEARSAL)
    bridge.restore_expression_labels(base[3])
    books = (
        *base,
        Books(doc, course.ALONE),
        Books(doc, course.TOGETHER),
        Books(doc, course.CROSSED),
    )
    paired = matched(books, steps)
    lessons, plan = paired[arm]
    counts = [
        sum(len(z.batch.documents) for z in plan if z.part == j) for j in range(7)
    ]
    assert (
        min(counts) > 0
        and counts[4] == 4 * counts[5]
        and counts[5] == counts[6] == lessons[5].n
    )
    assert len(steps) // 5 == 3050
    return (
        lessons,
        plan,
        dict(
            digest=old.digest(plan),
            matching={a: old.digest(p) for a, (_, p) in paired.items()},
            membership=common(plan),
            windows=[
                sum(len(z.batch.windows) for z in plan if z.part == j) for j in range(7)
            ],
            earlier_order=source["digest"],
            rehearsal_batches=len(steps) // 5,
            batches=len(plan),
            presented=counts,
            examples=[x.n for x in lessons],
            seed=s.SEED,
            epochs=s.EPOCHS,
        ),
    )


def dependencies():
    return [
        *incoming.dependencies(),
        *course.dependencies(),
        *[s.R / v for v in ("train.py", "learning.py")],
        s.path("course"),
        "research/return_value/learning.py",
        "research/return_value/printed_targets.py",
        "research/return_value/study.py",
        "research/reading_quantities/learning.py",
        "research/reading_quantities/study.py",
        "research/answer_address/restore.py",
        "research/carried_answer/restore.py",
        "research/carried_answer/learning.py",
        "research/carried_answer/train.py",
        "tests/test_crossed_train.py",
        "research/reading_windows/learning.py",
        c.check(s.PARENT, s.PIN),
        c.check(c.BASE / "return-value/course.json", s.REHEARSAL),
        "tests/test_answer_bridge_objective.py",
        "research/answer_bridge/learning.py",
        "research/answer_bridge/study.py",
        "research/retained_actions/study.py",
        "research/retained_actions/train.py",
        "research/retained_actions/loss.py",
        "research/answer_address/train.py",
        "tests/test_retained_actions.py",
    ]
