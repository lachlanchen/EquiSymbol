"""Matched document batches, target geometry and updates."""

from dataclasses import dataclass
import hashlib
import math
import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from equisymbol.ink_span import context
from equisymbol.document_eye import reader as m, observe as v, overlap as ov
from . import atlas as a, study as z, streams
from .study import c, parent


HIDE = 1 / 8
FIELD = 0.06
REPRESENT = 0.20
EPOCHS = 4
RATE = (2.2e-5, 3.5e-4)
BUDGET = 18
METRICS = (
    "total",
    "bce",
    "positive",
    "overlap",
    "representation",
    "documents",
    "locations",
    "masked",
    "positives",
    "norm",
)


class Data:
    def __init__(self, pin):
        self.record = d = z.read("streams", pin)
        src = z.read("patches", d["original"])
        self.units = list(z.lines(d, streams.PAGES))
        self.given = a.as_map(src, a.BODIES, "<f4", (-1, 6))
        self.issues = a.as_map(src, a.QUESTIONS, "<i4", (-1,))
        self.seen = a.as_map(d, streams.SENSE, "<f4", (-1, v.CHANNELS))
        self.align = a.as_map(d, streams.TARGET, "<i2", (-1, 2))
        self.lengths = np.asarray(
            [
                [min(row["n"], ov.LIMIT), row["seen"] or min(row["n"], ov.LIMIT)]
                for row in self.units
            ]
        )
        assert self.lengths.min() > 0 and self.lengths.max() <= ov.LIMIT
        assert len(self.units) == d["counts"]["questions"]

    def one(self, i, visual):
        row = self.units[i]
        n = int(self.lengths[i, int(visual)])
        q = v.sharp(self.issues[row["ask"] : row["ask"] + row["q"]])
        if visual and row["seen"] > 0:
            lo = row["visual"]
            off = row["target"]
            image = self.seen[lo : lo + n]
            supervision = self.align[off : off + n]
        else:
            marks = self.given[row["start"] : row["start"] + n]
            supervision = marks[:, 4:6]
            image = v.annotated(marks[:, 4], marks[:, :4], row["size"])
        return image, q, supervision

    def group(self, indices, visual, device):
        page, q, y = zip(*(self.one(i, visual) for i in indices))
        return package(page, q, y, device)


@dataclass
class Targets:
    data: m.Batch
    clean: torch.Tensor
    answer: torch.Tensor


def package(pages, questions, supervision, device):
    batch = m.batch(pages, questions, device)
    b, d = batch.page.shape[:2]
    info = np.zeros((b, d, 2), dtype=np.int64)
    info[:, :, 0] = -1
    for i, g in enumerate(supervision):
        assert g.shape == (len(pages[i]), 2)
        info[i, : len(g)] = g
    truth = torch.as_tensor(info, device=device)
    return Targets(batch, truth[:, :, 0], truth[:, :, 1].float())


def schedule(lengths, budget):
    rng = np.random.default_rng(z.SEED)
    for epoch in range(EPOCHS):
        bins = {}
        for i in rng.permutation(len(lengths)):
            need = (int(lengths[i, epoch % 2]) + m.WINDOW - 1) // m.WINDOW
            bins.setdefault(need, []).append(int(i))
        batches = []
        for need in sorted(bins):
            items = bins[need]
            size = max(1, budget // need)
            batches.extend(items[p : p + size] for p in range(0, len(items), size))
        groups = [batches[k] for k in rng.permutation(len(batches))]
        assert sorted(i for group in groups for i in group) == list(range(len(lengths)))
        yield groups


def gradient_rate(step, total):
    if not 1 <= step <= total:
        raise ValueError("Update outside the schedule")
    x = step / total
    return (
        x / 0.06
        if x <= 0.06
        else 0.05 + 0.475 * (1.0 + math.cos(math.pi * (x - 0.06) / 0.94))
    )


def digest(model):
    h = hashlib.sha256()
    for k, x in sorted(model.state_dict().items()):
        h.update(k.encode("utf8"))
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def inherited():
    state = load_file(parent.bank_state()[0])
    prior = context.Reader(a.SIZE, 11)
    prior.load_state_dict(state)
    return prior


class Expert(nn.Module):
    """Only learned by Predict. Neither predictor nor targets are used to answer."""

    def __init__(self):
        super().__init__()
        d = m.D
        self.mlp = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 384), nn.GELU(), nn.Linear(384, d)
        )

    def forward(self, h, teacher, missing):
        trained = F.normalize(self.mlp(h).float(), dim=-1)
        target = F.normalize(teacher.float(), dim=-1)
        errors = (trained - target).square().sum(-1)
        return (missing * errors).sum() / missing.sum().clamp_min(1)


def cost(logits, conditional, answers, mask, table):
    """Both positive and joint targets depend on the total number of marks.
    The same weights apply to a fully blank optical projection.
    """
    count = answers.sum(-1).long()
    expected = table.index_select(0, count)
    diff = conditional - expected[:, None, :]
    positive = (diff.square().sum(-1) * answers).sum(1).mean()
    prob = logits.sigmoid()
    field = conditional * prob[:, :, None]
    joint = field - answers[:, :, None] * expected[:, None, :]
    error = (joint.square().sum(-1) * mask).sum(1).mean()
    membership = F.binary_cross_entropy_with_logits(logits, answers, reduction="none")
    bce = ((membership * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
    return bce, positive, error


def loss(model, expert, teacher, sample, hidden, table, compact, amp):
    data, clean, answers = sample.data, sample.clean, sample.answer
    live = data.active()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if teacher is not None:
            with torch.no_grad():
                target = m.encode(teacher, data, recovered=clean)[0].detach()
        logits, conditional, state = model(data, hidden, compact)
        bce, positive, error = cost(logits, conditional, answers, live, table)
        extra = (
            expert(state, target, hidden)
            if teacher is not None
            else logits.new_zeros(())
        )
        total = bce + FIELD * (positive + error) + REPRESENT * extra
    metrics = torch.stack(
        [
            total,
            bce,
            positive,
            error,
            extra,
            logits.new_tensor(len(live)),
            live.sum(),
            hidden.sum(),
            answers.sum(),
        ]
    ).detach()
    return total, metrics


def occlude(batch, generator):
    live = batch.active()
    b, n = live.shape
    group = torch.rand((b, n // 4), device=live.device, generator=generator)
    return (group < HIDE).repeat_interleave(4, 1) & live


def features(device):
    phi = np.zeros((1 + ov.LIMIT, ov.DIM), np.float32)
    phi[1:] = ov.phi(np.arange(1, ov.LIMIT + 1))
    return torch.as_tensor(phi, device=device)


class Session:
    def __init__(self, kind, compact):
        self.model = m.PageReader(inherited())
        self.expert = Expert()
        self.masker = torch.Generator(device="cuda").manual_seed(z.SEED + 1)
        self.start = digest(self.model)
        self.model.cuda().train()
        self.teacher = None
        self.compact = compact
        first = list(self.model.prior.parameters())
        second = list(self.model.field.parameters())
        if kind == "predict":
            self.teacher = inherited().cuda().requires_grad_(False).eval()
            self.expert.cuda().train()
            second += list(self.expert.parameters())
        elif kind != "field":
            raise ValueError(kind)
        self.parameters = first + second
        self.table = features("cuda")
        self.opt = torch.optim.AdamW(
            [dict(params=params, lr=lr) for params, lr in zip((first, second), RATE)],
            weight_decay=0.01,
            fused=True,
        )

    def step(self, sample, step, total):
        self.opt.zero_grad(set_to_none=True)
        for g, lr in zip(self.opt.param_groups, RATE):
            g["lr"] = lr * gradient_rate(step, total)
        hidden = occlude(sample.data, self.masker)
        value, metrics = loss(
            self.model,
            self.expert,
            self.teacher,
            sample,
            hidden,
            self.table,
            self.compact,
            True,
        )
        value.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters, 1.0)
        self.opt.step()
        return torch.cat((metrics, norm[None])), hidden


def filename(k):
    return z.W / (k + ".safetensors")


def restored(record, device="cuda"):
    model = m.PageReader(context.Reader(a.SIZE, 11))
    state = load_file(c.check(filename(record["stage"]), record["state"]))
    model.load_state_dict(state)
    assert digest(model) == record["final"]
    return model.to(device).eval().requires_grad_(False)
