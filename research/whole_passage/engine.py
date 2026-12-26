"""Fit the two writing rules using exactly one lower representation per print."""

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from equisymbol.visual_dialogue import (
    reading_gain as gain,
    complete_path as law,
    surface,
)
from research.question_contrast import learning as l
from research.twin_print import engine as original
from research.twin_print.engine import prior, old, loaded as loaded
from . import study as s
from .study import c

BODY = s.W / "weights"
SEED = 1261228
TRACK = ("ce", "tilt", "largest", "largest_weight", "every_action_above_half")


def bind(data, *paths):
    return data["bindings"] | s.bind(
        s.R / "engine.py",
        s.M,
        "research/twin_print/train.py",
        "research/twin_print/engine.py",
        "research/twin_print/affinity.py",
        s.path("data"),
        "research/question_contrast/learning.py",
        "research/question_contrast/engine.py",
        "research/parallel_pages/write.py",
        "research/reading_field/study.py",
        prior.path("fit-plane"),
        prior.path("recount"),
        prior.trained("plane"),
        prior.R / "study.py",
        prior.R / "trial.py",
        prior.M,
        prior.gain.M,
        old.R / "learner.py",
        old.R / "study.py",
        c.M / "network.py",
        c.M / "question_contrast.py",
        c.M / "surface.py",
        c.R / "learn.py",
        "research/stream_runtime.py",
        *paths,
    )


def file(name):
    if name not in s.FITS:
        raise ValueError(name)
    return BODY / (name + ".safetensors")


def fresh(device):
    teacher = original.fresh(device)
    assert len(teacher) == len(s.FITS)
    return dict(zip(s.FITS, teacher.values(), strict=True))


def plan(data):
    order = np.random.default_rng(SEED).permutation(len(data))
    for i in range(0, len(data), 8):
        yield [data[int(j)] for j in order[i : i + 8]]


def schedule(data):
    return c.digest(
        c.orjson.dumps([[(u["id"], u["i"]) for u in batch] for batch in plan(data)])
    )


def step(net, cache, arms, lessons, number, total):
    for _, op in arms.values():
        op.zero_grad(set_to_none=True)
    metrics = torch.zeros(
        (len(arms), len(TRACK)), device=net.device, dtype=torch.float64
    )
    n = len(lessons)
    labels = tokens = 0
    for lesson in lessons:
        p = l.reading(net, cache, lesson)
        assert p.pair is None
        labels += sum(map(len, p.replies))
        tokens += sum(p.lengths) + sum(map(len, p.replies)) - 2
        for i, (name, (delta, _)) in enumerate(arms.items()):
            with delta.apply_to(net.model):
                logits = l.scores(net, p)
                loss, track = law.loss(logits, p.replies, name)
                (loss / n).backward()
                metrics[i] += track / n
                del logits, loss
        del p
    lr = l.rate(number, total)
    norms = []
    for delta, op in arms.values():
        norms.append(clip_grad_norm_(delta.parameters(), 1.0, error_if_nonfinite=True))
        op.param_groups[0]["lr"] = lr
        op.step()
    a = torch.cat((metrics, torch.stack(norms).double()[:, None]), 1)
    if (
        not torch.isfinite(a).all()
        or a[:, :3].min() < -3e-5
        or (a[:, 1] + 3e-5 < a[:, 0]).any()
    ):
        raise ArithmeticError("Invalid training loss")
    return dict(
        update=number,
        lr=lr,
        labels=labels,
        questions=n,
        tokens=tokens,
        arms={
            k: dict(zip((*TRACK, "gradient"), values, strict=True))
            for k, values in zip(arms, a.tolist(), strict=True)
        },
    )


@torch.no_grad()
def independent(net, p):
    # Compare both scalar losses and every logit derivative with the
    # analytic weighted categorical gradient in binary64, including EOS.
    scores = l.scores(net, p, recompute=False).float()
    choices = [*range(surface.CONTENT), *surface.STOPS]
    select = scores.double().cpu().numpy()[:, choices]
    peak = select.max(axis=1, keepdims=True)
    exps = np.exp(select - peak)
    total = exps.sum(axis=1, keepdims=True)
    prob = exps / total
    ids = [
        j if j < surface.CONTENT else surface.CONTENT + surface.STOPS.index(j)
        for path in p.replies
        for j in path
    ]
    rows = np.arange(len(ids))
    f = np.log(total[:, 0]) - (select - peak)[rows, ids]
    fixed = prob.copy()
    fixed[rows, ids] -= 1
    weights = np.exp(f - f.max())
    report = {}
    for k in s.FITS:
        if k == "mean":
            expected, u = f.mean(), np.full_like(f, 1 / len(f))
        else:
            expected, u = f.max() + np.log(weights.mean()), weights / weights.sum()
        reference = fixed * u[:, None]
        with torch.enable_grad():
            z = scores.detach().requires_grad_(True)
            loss, _ = law.loss(z, p.replies, k)
            (actual,) = torch.autograd.grad(loss, z)
        full = actual.cpu().numpy()
        drift = float(np.max(np.abs(full[:, choices] - reference)))
        full[:, choices] = 0.0
        offset = abs(float(loss) - float(expected))
        assert drift < 3e-6 and offset < 2e-5 and not full.any()
        report[k] = dict(
            gradient_max_difference=drift,
            objective_difference=offset,
            minimum_weight=float(u.min()),
            maximum_weight=float(u.max()),
        )
    error = float(abs(prob.sum(1) - 1).max())
    assert error < 1e-10
    return dict(
        positions=len(ids), choices=len(choices), mass_error=error, checks=report
    )


def gradient(net, p, rule):
    delta = gain.Gain().to(net.device)
    values = []
    for recompute in (False, True):
        delta.zero_grad(set_to_none=True)
        with delta.apply_to(net.model):
            logits = l.scores(net, p, recompute=recompute)
            loss, _ = law.loss(logits, p.replies, rule)
            loss.backward()
        values.append(l.grad(delta).detach().clone())
    a, b = values
    assert len(a) == gain.COUNT and torch.isfinite(a).all() and a.abs().max() > 0
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    return dict(
        parameters=len(a),
        different=int((a != b).sum()),
        maximum=float((a - b).abs().max()),
    )
