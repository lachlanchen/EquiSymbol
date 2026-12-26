"""Frozen Plane under a pair of gains, with a common lower prefix per question."""

from functools import lru_cache
from contextlib import contextmanager

import torch
import numpy as np
from torch.nn.utils import clip_grad_norm_
from equisymbol.visual_dialogue import (
    reading_gain as gain,
    reading_rotation as rotation,
    surface,
)
from research.question_contrast import learning as l
from research.visual_dialogue import common as c, learn, prepare
from research.parallel_pages.write import verified
from research.reading_field import study as device
from research.ink_prediction import study as old, learner
from research.reading_rotation import study as prior, trial
from . import study as s, affinity


def bind(data, *paths):
    return data["bindings"] | s.bind(
        s.R / "engine.py",
        s.R / "affinity.py",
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


@contextmanager
def loaded(log, cert):
    plane, _ = verified(cert)
    with device.restore(old.FOLDER, log) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        trial.check_clean(net, plane["base"])
        recovery = rotation.read(
            "plane", file=prior.trained("plane"), digest=plane["weights"]
        )
        assert learn.digest(recovery.state_dict()) == plane["terminal"]
        log.update(plane=plane["weights"], origin=plane["base"])
        with rotation.install(net.model, recovery, origin=plane["base"]):
            yield net
        trial.check_clean(net, plane["base"])


def file(name):
    if name not in s.FITS:
        raise ValueError(name)
    return s.BODY / (name + ".safetensors")


def fresh(device):
    def arm():
        delta = gain.Gain().to(device)
        assert sum(u.numel() for u in delta.parameters()) == gain.COUNT == 81920
        return delta, torch.optim.AdamW(
            delta.parameters(),
            lr=0.001 / 32,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
            fused=device.type == "cuda",
        )

    return {name: arm() for name in s.FITS}


def plan(data):
    rng = np.random.default_rng(1200794)
    for _ in range(2):
        order = rng.permutation(len(data))
        for i in range(0, len(order), 4):
            yield [
                lesson for j in order[i : i + 4] for lesson in data[int(j)]["lessons"]
            ]


def schedule(data):
    return c.digest(
        c.orjson.dumps([[(u["id"], u["i"]) for u in batch] for batch in plan(data)])
    )


@lru_cache(None)
def objective(device):
    return affinity.Partition.real(device)


def step(net, cache, arms, lessons, number, total):
    for _, op in arms.values():
        op.zero_grad(set_to_none=True)
    metrics = torch.zeros((len(arms), 2), device=net.device, dtype=torch.float64)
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
                loss, track = objective(net.device).loss(logits, p.replies, name)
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
    if not torch.isfinite(a).all() or a[:, 1].min() < -3e-5:
        raise ArithmeticError("Invalid training loss")
    return dict(
        update=number,
        lr=lr,
        labels=labels,
        questions=n,
        tokens=tokens,
        arms={
            k: dict(ce=x, distance=y, gradient=z)
            for k, (x, y, z) in zip(arms, a.tolist(), strict=True)
        },
    )


@torch.no_grad()
def independent(net, p):
    scores = l.scores(net, p, recompute=False)
    partition = objective(net.device)
    ce, h = partition.report(scores, p.replies[0])
    index = surface.partner()
    raw = scores.double().cpu().numpy()
    prob = raw[:, [*range(surface.CONTENT), *surface.STOPS]]
    prob -= prob.max(axis=1, keepdims=True)
    prob = np.exp(prob)
    prob /= prob.sum(axis=1, keepdims=True)
    coarse = np.array([np.bincount(index.roots, weights=row) for row in prob])
    x, z = np.split(coarse, 2)
    total = np.sqrt(x * z).sum(-1)
    expected = -np.log(total).mean()
    ids = [
        i if i < surface.CONTENT else surface.CONTENT + surface.STOPS.index(i)
        for rep in p.replies
        for i in rep
    ]
    nll = -np.log(prob[np.arange(len(ids)), ids]).mean()
    assert abs(float(h) - expected) < 2e-5 and abs(float(ce) - nll) < 2e-5
    assert np.allclose(coarse.sum(1), 1, atol=1e-11, rtol=0)
    assert np.all(total + 1e-12 >= np.sqrt(np.multiply(*np.split(prob, 2))).sum(1))
    return dict(
        events=len(index.roots),
        groups=len(partition.sizes),
        largest=int(partition.sizes.max()),
        target_steps=len(x),
        max_mass_error=float(abs(coarse.sum(1) - 1).max()),
        ce_abs=abs(float(ce) - nll),
        distance_abs=abs(float(h) - expected),
    )


def gradient(net, p):
    delta = gain.Gain().to(net.device)
    values = []
    for recompute in (False, True):
        delta.zero_grad(set_to_none=True)
        with delta.apply_to(net.model):
            logits = l.scores(net, p, recompute=recompute)
            loss, _ = objective(net.device).loss(logits, p.replies, "affinity")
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
