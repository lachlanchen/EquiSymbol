"""Common single-card environment and authenticated private image planes."""

from contextlib import contextmanager
from functools import lru_cache
import os

import numpy as np
from equisymbol.visual_dialogue import reading_gain as g
from research.visual_dialogue import common as c, prepare
from research.reading_field import study as device
from research.ink_prediction import study as prior, emit, learner
from . import study as s, project


class Pages(prepare.Planes):
    """Use the original right/left-padding code with our two-plane examples."""

    def __init__(self, pin, *, train):
        self.meta = s.read("data", pin)
        files = self.meta["files"]
        key = project.LISTS[int(not train)]
        self.turns = list(c.consume(s.FOLDER / key, files[key]))
        assert len(self.turns) == (
            self.meta["training"]["pages"]
            if train
            else self.meta["evaluation"]["requests"]
        )
        self.path = c.check(s.FOLDER / "surfaces", files["surfaces"])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=20)(self._uncached)

    def prompts(self, items):
        return [self.prompt(rec) for rec in items]


def group(batch):
    return [batch[i : i + s.ORDER] for i in range(0, len(batch), s.ORDER)]


def counts(seq):
    rows = [r for page in seq for r in page["examples"]]
    return dict(
        pages=len(seq),
        questions=len(rows),
        labels=sum(len(q["target"]) for q in rows),
        passed=sum(len(q["turn"]["ids"]) + len(q["target"]) - 1 for q in rows),
    )


def worst(rows):
    def area(p):
        q = p["examples"]
        return len(q) * max(len(r["turn"]["ids"]) + len(r["target"]) - 1 for r in q)

    return dict(
        padded=max(range(len(rows)), key=lambda j: area(rows[j])),
        actions=max(range(len(rows)), key=lambda j: counts([rows[j]])["labels"]),
        single=min(range(len(rows)), key=lambda j: area(rows[j])),
    )


def train_link():
    p = prior.path("fit-ink")
    item = c.read(p, s.INK)
    if item["arm"] != "ink" or item["trainable"] != 12124160:
        raise ValueError("Different parent")
    c.check(prior.WEIGHTS / "ink.safetensors", item["weights"])
    return item


def bindings(data, *sources):
    return s.read("data", data)["bindings"] | s.bind(
        s.path("data"),
        s.R / "engine.py",
        s.M / "network.py",
        prior.path("fit-ink"),
        prior.WEIGHTS / "ink.safetensors",
        prior.R / "study.py",
        prior.R / "emit.py",
        prior.R / "fit.py",
        prior.R / "learner.py",
        c.R / "learn.py",
        "research/reading_field/study.py",
        "research/stream_runtime.py",
        *sources,
    )


@contextmanager
def loaded(log):
    item = train_link()
    with device.restore(prior.FOLDER, log) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        delta = emit.activate(net, "ink", item)
        log.update(
            ink=item["weights"],
            update=sum(p.numel() for p in delta.parameters()),
            origin=g.identity(g.snapshot(net.model)),
        )
        if (
            delta.training
            or any(p.requires_grad for p in delta.parameters())
            or log["update"] != 12124160
            or log["parameters"] != 8767123696
        ):
            raise ValueError("Require the same frozen reader")
        with delta.apply_to(net.model):
            yield net
        if delta.in_use or g.identity(g.snapshot(net.model)) != log["origin"]:
            raise ArithmeticError("Did not restore the reader")


def file(arm):
    if arm not in s.FITS:
        raise ValueError("Invalid arm")
    return s.WEIGHTS / (arm + ".safetensors")


def state(arm, fit):
    return g.read(file(arm), digest=fit["updates"][arm]["sha"])


def train_schedule(data):
    plan = group(data)
    digest = c.digest(c.orjson.dumps([[int(p["i"]) for p in batch] for batch in plan]))
    size = counts(data)
    return size | dict(
        steps=len(plan),
        sequence=digest,
        distinct=len(np.unique([p["source"] for p in data])),
    )
