"""Same paired glyph windows in both arms. Only the assignment term changes."""

from collections import defaultdict
import random
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from equisymbol import addressed_reader as law, number_places as g
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.responsive_page import assets
from research.answer_address import learning as prior
from research.answer_address.learning import Task, old
from research.return_value import learning as incoming
from research.reading_transfer.batches import transfer
from research.reading_windows.learning import m, LIMIT
from . import course, study as s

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
        if part == course.TOGETHER:
            self.competitors = tensor(
                np.load(file(path / "contrast.npy"), allow_pickle=False).astype("i8")
            )
            assert self.competitors.size(0) == self.views

    def plan(self, epoch):
        if self.competitors is None:
            return super().plan(epoch)
        rng = random.Random(s.SEED + epoch)
        blocks = defaultdict(list)
        for i in range(0, self.n, 2):
            pair = slice(i, i + 2)
            blocks[
                (
                    int(self.width[pair].max() - 1) // 128,
                    int(self.groups[pair].max() - 1) // 64,
                )
            ].append(i)
        for starts in blocks.values():
            rng.shuffle(starts)
        out = []
        for starts in blocks.values():
            rows = []
            total = 0
            for j in starts:
                n = int(self.pages[j : j + 2, 1].sum())
                assert n <= LIMIT
                if total + n > LIMIT:
                    out.append(self.batch(rows))
                    rows = []
                    total = 0
                rows.extend([j, j + 1])
                total += n
            if rows:
                out.append(self.batch(rows))
        rng.shuffle(out)
        assert np.array_equal(
            np.sort(np.concatenate([q.documents for q in out])), np.arange(self.n)
        )
        assert np.array_equal(
            np.sort(np.concatenate([q.windows for q in out])), np.arange(self.views)
        )
        return out


def restore_expression_labels(lesson):
    """Apply the same fourth-task restore as return_value.printed_targets.

    The incoming batch builder has a host array named 'labels' that
    shadows Printed.labels. Keep the array alongside its device tensor.
    """
    if not isinstance(lesson, incoming.Printed):
        raise TypeError("Expected the original printed-value lesson")
    windows = vars(lesson)["labels"]
    if not isinstance(windows, np.ndarray) or not torch.equal(
        lesson.target.cpu(), torch.as_tensor(windows, dtype=torch.long)
    ):
        raise ValueError("Window targets changed before rehearsal")
    lesson.window_targets = vars(lesson).pop("labels")
    assert callable(lesson.labels)


def schedule(pin):
    doc = s.read("course", pin)
    assert doc["verified"]
    for k in doc["files"]:
        s.file(doc, k)
    base, steps, source = incoming.schedule(s.REHEARSAL)
    restore_expression_labels(base[3])
    r = random.Random(s.SEED)
    # Sampling without replacement is over the former updates. A former course
    # may have visited the same item on more than one update.
    plan = r.sample(steps, len(steps) // 5)
    lessons = (*base, Books(doc, course.ALONE), Books(doc, course.TOGETHER))
    for epoch in range(s.EPOCHS):
        for j in (4, 5):
            plan.extend(Task(j, z) for z in lessons[j].plan(epoch))
    r.shuffle(plan)
    counts = [
        sum(len(z.batch.documents) for z in plan if z.part == j) for j in range(6)
    ]
    assert min(counts) > 0 and counts[4] == 2 * counts[5]
    assert counts[5] == lessons[5].n * s.EPOCHS
    assert (
        old.digest(plan)
        == "d53d7822d31f4f7eb8f0e5bda374341e4788c330c68cc7def209ef7b1f8850a5"
    )
    return (
        lessons,
        plan,
        dict(
            digest=old.digest(plan),
            earlier_order=source["digest"],
            rehearsal_batches=len(steps) // 5,
            batches=len(plan),
            presented=counts,
            examples=[x.n for x in lessons],
            seed=s.SEED,
            epochs=s.EPOCHS,
        ),
    )


def log_mass(r, member, targets):
    local = (
        r.log_quote.gather(1, targets.clamp_min(0))
        .masked_fill(targets < 0, -1e30)
        .logsumexp(1)
    )
    terms = local[member.clamp_min(0)].masked_fill(member < 0, -1e30)
    return (terms + r.log_view).logsumexp(1)


def assignment(r, member, labels, rival):
    # Quoting and acceptance logits scale a complete row equally and cancel.
    right = log_mass(r, member, labels)
    other = log_mass(r, member, rival)
    gain = (right - other).reshape(-1, 2).sum(1)
    return F.softplus(-gain), gain


def pair_loss(out, scene, labels, step, lesson):
    d = step.documents
    assert np.array_equal(d[::2] ^ 1, d[1::2])
    keys = torch.as_tensor(step.windows, device=lesson.device, dtype=torch.long)
    rival = lesson.competitors.index_select(0, keys)
    return assignment(out.positive, scene.page, labels[0], rival)


@torch.inference_mode()
def inspect(net, lessons, task):
    lesson = lessons[task.part]
    args, labels = lesson.packet(task.batch)
    out = net.eval()(*args)
    costs, delta = pair_loss(out, args[2], labels, task.batch, lesson)
    net.train()
    assert torch.isfinite(delta).all() and delta.abs().max() < 1000
    return dict(
        pairs=costs.numel(),
        min_margin=float(delta.min()),
        max_margin=float(delta.max()),
        mean_penalty=float(costs.mean()),
    )


def probes(lessons, steps):
    for j in range(6):
        subset = [z for z in steps if z.part == j]
        yield max(subset, key=lambda t: t.batch.estimates[0])
        yield max(subset, key=lambda t: t.batch.estimates[1])
    absent = int(lessons[0].none.long().argmax())
    assert lessons[0].none[absent]
    yield Task(0, lessons[0].batch([absent]))


def update(arm, net, opt, lessons, task, i, n):
    assert arm in s.FITS
    if task.part < 4:
        return incoming.update("cloze", net, opt, lessons, task, i, n)
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * old.ramp(i, n)
    lesson = lessons[task.part]
    args, labels = lesson.packet(task.batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(*args)
    errors = law.objective(out, args[2], *labels)
    if task.part == 5:
        extra, _ = pair_loss(out, args[2], labels, task.batch, lesson)
        # Each pair contributes half a loss. Split it over its two members.
        errors = errors + extra.repeat_interleave(2) * (
            0.25 if arm == "paired" else 0.0
        )
    errors.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    yes = out.log_odds.detach().sigmoid()
    quote = out.positive.log_kind[:, 0].detach().exp() * yes
    return torch.stack(
        [
            errors.detach().sum(),
            errors.detach().amax(),
            norm,
            quote.sum(),
            (yes - quote).sum(),
            (1 - yes).sum(),
        ]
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
        "research/reading_windows/learning.py",
        c.check(s.PARENT, s.PIN),
        c.check(c.BASE / "return-value/course.json", s.REHEARSAL),
        "tests/test_answer_bridge_objective.py",
    ]
