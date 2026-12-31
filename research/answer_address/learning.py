"""Identical optical training batches, layouts and number inventory in both fits."""

from dataclasses import dataclass
import random
import numpy as np
from safetensors.torch import load_file
import torch

from equisymbol import addressed_reader as m, number_places as g
from equisymbol.evidence_reader import EvidenceReader
from research.reading_windows import learning as old
from research.paragraph_arithmetic import learning as math
from . import course, study as s
from .study import calc, articles


def dependencies():
    return [
        *course.dependencies(),
        s.R / "learning.py",
        s.R / "train.py",
        s.path("course"),
        articles.path("joint"),
        calc.path("places"),
        calc.R / "learning.py",
        calc.R / "train.py",
        articles.R / "learning.py",
        "research/reading_transfer/batches.py",
        "equisymbol/phrase_system.py",
    ]


def initial(arm, device="cuda"):
    assert arm in s.ARMS
    torch.manual_seed(s.SEED)
    weights = calc.read("places", s.PLACES)
    other = articles.read("joint", s.JOINT)
    assert weights["course"] == s.NUMBERS and other["course"] == s.LESSONS
    raw = load_file(str(calc.file(weights, "places.safetensors")))
    parents = load_file(str(articles.file(other, "joint.safetensors")))
    n = raw["base.book.codes"].shape[0]
    assert n == parents["base.book.codes"].shape[0]
    net = m.Reader(EvidenceReader(n, depth=12), addressed=arm == "address")
    assert set(raw) == set(net.state_dict()) - {
        "decision." + k for k in net.decision.state_dict()
    }
    for k in net.decision.state_dict():
        raw["decision." + k] = parents["decision." + k]
    net.load_state_dict(raw, strict=True)
    return net.to(device).train().requires_grad_(True)


class Books(old.Lesson):
    def __init__(self, present, data, part="train", device="cuda"):
        super().__init__(present, part, device)
        with np.load(s.file(data, part + ".npz"), allow_pickle=False) as v:

            def tensor(k):
                return torch.from_numpy(v[k].astype(np.int64)).to(device)

            self.owner = tensor("view")
            self.first = tensor("first")
            self.last = tensor("last")
            self.values = tensor("values")
            self.none = tensor("absent").bool()
        assert self.values.shape == (self.n, g.MAXIMUM) and self.maxcount <= 16
        self.placeholders = torch.zeros((1, g.MAXIMUM, g.ORDER_DIM), device=device)

    def packet(self, step):
        (field, bounds), (_, members, targets, lang) = self.read(step)
        ids = torch.as_tensor(step.documents, device=self.device, dtype=torch.long)

        def take(x):
            return x.index_select(0, ids)

        n = len(ids)
        values = take(self.values)
        scene = m.Scene(
            members,
            take(self.owner),
            take(self.first),
            take(self.last),
            self.placeholders.expand(n, -1, -1),
            values <= g.PERCENT,
        )
        labels = torch.full_like(lang, course.ar.LABEL)
        return (field, bounds, scene), (targets, values, labels, take(self.none), lang)


class Numbers(math.Lesson):
    def packet(self, step):
        args, (targets, values, labels) = super().packet(step)
        ids = torch.as_tensor(step.documents, device=self.device, dtype=torch.long)
        lang = self.lang.index_select(0, ids)
        return args, (
            targets,
            values,
            labels,
            torch.zeros_like(labels, dtype=torch.bool),
            lang,
        )


@dataclass(frozen=True)
class Task:
    part: int
    batch: old.Batch

    def stamp(self):
        return bytes([self.part]) + self.batch.stamp()


def plan(lessons, epoch):
    groups = [lesson.plan(epoch) for lesson in lessons]
    order = [Task(j, z) for j, group in enumerate(groups) for z in group]
    random.Random(s.SEED + epoch).shuffle(order)
    assert sum(len(t.batch.documents) for t in order) == 231446
    assert max(len(t.batch.windows) for t in order) <= 32
    return order


def arrange(pin):
    d = s.read("course", pin)
    assert d["articles"] == s.LESSONS and d["arithmetic"] == s.NUMBERS and d["verified"]
    present, _ = course.course_data()
    study = (Books(present, d), Numbers(calc.W / "train"))
    assert [x.n for x in study] == [162549, 68897]
    assert int(study[0].none.sum()) == 43253
    assert study[1].lang.eq(0).all()
    plans = [plan(study, j) for j in range(s.EPOCHS)]
    steps = [t for p in plans for t in p]
    config = dict(
        steps=list(map(len, plans)),
        digests=list(map(old.digest, plans)),
        seed=s.SEED,
        cases=[book.n for book in study],
        views=[book.views for book in study],
        updates=len(steps),
        exposures=sum(len(t.batch.documents) for t in steps),
    )
    return study, steps, config


def probes(study, steps):
    for j, lesson in enumerate(study):
        batches = [z.batch for z in steps if z.part == j]
        for z in math.pilot(lesson, batches):
            yield Task(j, z)
    if isinstance(study[0], Books):
        yield Task(0, study[0].batch([int(study[0].none.long().argmax())]))


def optimizer(net):
    groups = {}
    for k, v in net.named_parameters():
        peak = (
            2.4e-5
            if k.startswith("base.")
            else 1.2e-4
            if k.startswith("decision.")
            else 6e-5
        )
        decay = v.ndim >= 2 and not k.startswith(("base.book.", "base.sequence"))
        groups.setdefault((peak, decay), []).append(v)
    return torch.optim.AdamW(
        [
            dict(params=v, weight_decay=0.01 if decay else 0.0, peak=peak)
            for (peak, decay), v in groups.items()
        ],
        eps=1.0e-8,
        betas=(0.9, 0.999),
        fused=True,
    )


def update(net, opt, study, task, i, total):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * old.ramp(i, total)
    args, labels = study[task.part].packet(task.batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(*args)
    errors = m.objective(pred, args[2], *labels)
    errors.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    yes = pred.log_odds.detach().sigmoid()
    citation = pred.positive.log_kind[:, 0].detach().exp() * yes
    return torch.stack(
        [
            errors.detach().sum(),
            errors.detach().amax(),
            norm,
            citation.sum(),
            (yes - citation).sum(),
            (1 - yes).sum(),
        ]
    )


@torch.inference_mode()
def check(net, study, task):
    args, labels = study[task.part].packet(task.batch)
    out = net.eval()(*args)
    errors = m.objective(out, args[2], *labels)
    assert (
        torch.isfinite(errors).all() and errors.min() >= -1e-4 and errors.max() < 1000
    )
    r = out.positive
    ownership = args[2].page
    tile = r.log_quote.double().exp().sum(1)
    quote = (r.log_view.double().exp() * tile[ownership.clamp_min(0)]).sum(1)
    identity = torch.stack([quote, *[p.double().exp().sum(1) for p in r[3:]]], 1)
    positive = (identity * r.log_kind.double().exp()).sum(1)
    mass = (
        positive * out.log_odds.double().sigmoid() + (-out.log_odds.double()).sigmoid()
    )
    drift = float(torch.maximum((mass - 1).abs(), (positive - 1).abs()).max())
    assert drift < 2.0e-5
    net.train()
    return drift
