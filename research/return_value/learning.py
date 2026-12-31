"""Recover a unique printed value using the ordinary action probabilities."""

import random
import numpy as np
import torch
from torch.nn import functional as F

from equisymbol import addressed_reader as law, number_places as g
from research.reading_quantities import learning as base
from research.reading_quantities.learning import initial, old, optimizer, prior, Task
from . import study as s

__all__ = ["initial", "optimizer", "prior", "schedule", "update", "dependencies", "gap"]


def direct(out, labels, language):
    r = out.positive
    address = labels[:, 1:2]
    logp = r.log_kind[:, g.READ] + r.log_address.gather(1, address).flatten()
    return (
        F.softplus(-out.log_odds)
        - logp
        + 0.1 * F.cross_entropy(out.script, language, reduction="none")
    )


class Printed(prior.Numbers):
    def __init__(self, root):
        super().__init__(root)
        expr = np.load(root / "expressions.npy", allow_pickle=False)
        self.expressions = torch.from_numpy(expr).to(self.device)
        k, j, v, y = self.expressions.unbind(1)
        assert self.lang.eq(1).all() and (k == g.READ).all()
        assert torch.equal(self.y, y) and torch.equal(y, v)
        match = (self.value == y[:, None]) & (self.owner >= 0)
        assert (match.sum(1) == 1).all() and match.gather(1, j[:, None]).all()

    def labels(self, step):
        idx = torch.as_tensor(step.documents, device=self.device, dtype=torch.long)
        return self.expressions.index_select(0, idx)


def dependencies():
    return [*base.dependencies(), s.path("course")]


def schedule(pin):
    doc = s.read("course", pin)
    assert doc["qualification"]
    for k in doc["files"]:
        if k.startswith("train/"):
            s.file(doc, k)
    lessons, steps, info = base.schedule(s.CU)
    extra = Printed(s.W / "train")
    assert extra.n == 4 * doc["coverage"]["train"]["selected"]
    steps.extend(Task(3, z) for z in extra.plan(0))
    random.Random(s.SEED).shuffle(steps)
    lessons = (*lessons, extra)
    new = dict(
        info,
        seed=s.SEED,
        digest=old.digest(steps),
        batches=len(steps),
        examples=info["examples"] + [extra.n],
        presented=info["presented"] + [extra.n],
    )
    assert sum(new["presented"]) == sum(len(t.batch.documents) for t in steps)
    return lessons, steps, new


@torch.inference_mode()
def gap(net, lesson, step):
    if isinstance(lesson, base.Chinese):
        return base.gap(net, lesson, step)
    args, labels = lesson.packet(step)
    result = net.eval()(*args)
    fresh = direct(result, lesson.labels(step), labels[-1])
    delta = fresh - law.objective(result, args[2], *labels)
    assert torch.isfinite(delta).all() and delta.min() > -2e-5 and fresh.max() < 1000
    net.train()
    return dict(
        minimum=float(delta.min()),
        maximum=float(delta.max()),
        mean=float(delta.mean()),
        n=delta.numel(),
    )


def update(arm, net, opt, lessons, task, i, n):
    assert arm == "cloze"
    if task.part != 3:
        return base.update("calculation", net, opt, lessons, task, i, n)
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * old.ramp(i, n)
    lesson = lessons[3]
    args, (_, _, _, _, language) = lesson.packet(task.batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(*args)
    errors = direct(out, lesson.labels(task.batch), language)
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
