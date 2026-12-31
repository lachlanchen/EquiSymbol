"""A refinement of the accepted event, with no new inference feature."""

import random
import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from equisymbol import addressed_reader as law, number_places as g
from equisymbol.evidence_reader import EvidenceReader
from equisymbol.responsive_page import assets
from research.answer_address import learning as prior
from research.answer_address.learning import Task, old
from . import study as s
from .study import c


def pair_mass(log_kind, log_total, log_gap, amounts, expressions):
    """Log probability of any pair of mentions licensed by the equation.

    The action model already masks padding and all but strictly ordered
    addresses. Both operand orders are possible. An equal-valued pair
    contributes exactly once.
    """
    k, a, b, _ = expressions.unbind(1)
    x = amounts == a[:, None]
    y = amounts == b[:, None]
    match = (x[:, :, None] & y[:, None, :]) | (y[:, :, None] & x[:, None, :])
    address = torch.where(k[:, None] == g.TOTAL, log_total, log_gap)
    conditional = address.masked_fill(~match.flatten(1), law.MASK).logsumexp(1)
    return conditional + log_kind.gather(1, k[:, None]).squeeze(1)


def finer(out, amounts, expressions, language):
    r = out.positive
    lp = pair_mass(r.log_kind, r.log_total, r.log_gap, amounts, expressions)
    return (
        F.softplus(-out.log_odds)
        - lp
        + 0.1 * F.cross_entropy(out.script, language, reduction="none")
    )


def initial(device="cuda"):
    torch.manual_seed(s.SEED)
    meta, paths = assets(s.PARENT, s.PIN)
    weights = load_file(str(paths["state"]))
    net = law.Reader(
        EvidenceReader(weights["base.book.codes"].shape[0], depth=12), addressed=False
    )
    net.load_state_dict(weights, strict=True)
    assert sum(p.numel() for p in net.parameters()) == meta["trainable"] == 26678215
    return net.train().to(device).requires_grad_(True)


class Chinese(prior.Numbers):
    def __init__(self, root):
        super().__init__(root)
        expr = np.load(root / "expressions.npy", allow_pickle=False)
        self.expressions = torch.from_numpy(expr).to(self.device)
        k, a, b, y = self.expressions.unbind(1)
        assert self.lang.eq(1).all() and torch.equal(self.y, y)
        assert ((k == g.TOTAL) | (k == g.GAP)).all() and (b >= a).all()
        assert torch.equal(torch.where(k == g.TOTAL, a + b, b - a), y)
        ok = self.owner >= 0
        for v in (a, b):
            assert (
                ((self.value == v[:, None]) & ok).sum(1) >= (1 + (a == b).long())
            ).all()

    def expressions_for(self, z):
        ids = torch.as_tensor(z.documents, dtype=torch.long, device=self.device)
        return self.expressions.index_select(0, ids)


def schedule(pin):
    d = s.read("course", pin)
    for k in d["files"]:
        if k.startswith("train/"):
            s.file(d, k)
    replay = prior.s.read("course", s.REPLAY)
    assert (
        replay["articles"] == prior.s.LESSONS
        and replay["arithmetic"] == prior.s.NUMBERS
    )
    old_data, _ = prior.course.course_data()
    practice = (prior.Books(old_data, replay), prior.Numbers(prior.calc.W / "train"))
    extra = Chinese(s.W / "train")
    steps = prior.plan(practice, 0)
    assert [x.n for x in practice] == [162549, 68897]
    assert extra.n == d["coverage"]["train"]["retained"]
    for q in range(s.EPOCHS):
        steps.extend(Task(2, z) for z in extra.plan(q))
    random.Random(s.SEED).shuffle(steps)
    lessons = (*practice, extra)
    info = dict(
        digest=old.digest(steps),
        presented=[x.n * e for x, e in zip(lessons, (1, 1, s.EPOCHS), strict=True)],
        batches=len(steps),
        seed=s.SEED,
        peak_multiplier=0.5,
        examples=[x.n for x in lessons],
    )
    assert sum(info["presented"]) == sum(len(z.batch.documents) for z in steps)
    return lessons, steps, info


def optimizer(net):
    opt = prior.optimizer(net)
    for group in opt.param_groups:
        group["peak"] *= 0.5
    return opt


def update(arm, net, opt, lessons, task, i, n):
    if arm == s.ARMS[0] or task.part != 2:
        return prior.update(net, opt, lessons, task, i, n)
    assert arm == s.ARMS[1]
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * old.ramp(i, n)
    lesson = lessons[2]
    args, (_, values, _, _, language) = lesson.packet(task.batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(*args)
    errors = finer(out, values, lesson.expressions_for(task.batch), language)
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


@torch.inference_mode()
def gap(net, lesson, step):
    args, labels = lesson.packet(step)
    out = net.eval()(*args)
    old_error = law.objective(out, args[2], *labels)
    fresh = finer(out, labels[1], lesson.expressions_for(step), labels[-1])
    delta = fresh - old_error
    assert torch.isfinite(delta).all() and delta.min() > -2e-5 and fresh.max() < 1000
    net.train()
    return dict(
        minimum=float(delta.min()),
        maximum=float(delta.max()),
        mean=float(delta.mean()),
        n=delta.numel(),
    )


def dependencies():
    return [
        *prior.dependencies(),
        prior.s.R / "learning.py",
        prior.s.R / "study.py",
        prior.calc.R / "train.py",
        s.path("course"),
        c.check(prior.s.path("course"), s.REPLAY),
    ]
