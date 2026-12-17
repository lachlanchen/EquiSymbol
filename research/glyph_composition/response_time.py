"""Can the complete writer reuse optical and causal state on one CPU?"""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from itertools import islice
from time import perf_counter
import sys

import torch

from equisymbol.book_composer import Volumes
from equisymbol.strip_memory import accelerate
from equisymbol.strip_writer import Writer, palette
from research.stream_legend import read, sha, write
from . import articles as a, grade, learn, produce, timing, result, source as d


OUT = d.OUT / "reply-time.json"
OPENING = "1c47e8752e6e1b6740593c8ac364671802e343ba47becab200544a8a6dd7b0dc"


def require(pin):
    if not __debug__ or not pin or sha(result.OUT) != pin or sha(timing.TARGET) != OPENING:
        raise ValueError("Finish grading and verify the opening comparison first")
    assert read(result.OUT)["code"] == sha(result.__file__)
    checked = grade.verify(read(result.OUT)["source"])
    config = produce.certified(checked["bindings"]["freeze"])["bindings"]
    access = read(timing.TARGET)
    assert access["bindings"] == timing.bindings()
    assert config["inputs"] == timing.INPUTS
    return config


def sample(src):
    book = [r for r in a.original(src) if r.layout == "opened" and r.number in timing.PICK]
    assert tuple(r.number for r in book) == timing.PICK
    other = list(islice(a.fresh(src), 8)) + list(islice(a.broad(src), 8))
    assert len(other) == 16
    return book + other


class Trace:
    def __init__(self, n):
        self.seen = []
        self.n = n

    def project(self, result):
        opened, r = result
        ids = tuple((x.kind, x.start, x.width, x.alternatives) for x in r.actions)
        values = dict(
            article=timing.signature(opened) if opened is not None else None,
            answer=r.ink.fingerprint,
            stop=r.stop,
            path=ids,
        )
        self.seen.append((values, tuple(x.mass for x in r.actions)))
        return values

    def check(self):
        entries = self.seen[2:]
        assert len(entries) == 6 * self.n
        maxima = 0.0
        errors = Counter()
        changed = set()
        stops = Counter()
        for j, (out, p) in enumerate(entries):
            index = j % self.n
            exp, probs = entries[index]
            if j < self.n:
                stops[out["stop"]] += 1
            for name in exp:
                if exp[name] != out[name]:
                    errors[name] += 1
                    changed.add(index)
            for x, y in zip(p, probs):
                maxima = max(maxima, abs(x - y))
        return dict(
            changed=len(changed), fields=errors, max_probability_change=maxima, baseline_stops=stops
        )


def run(agent, collection):
    def ask(req):
        if req.layout == "opened":
            return agent.look_up(req.question, collection)
        return None, agent.writing(req.article, req.question)

    return ask


def restore(config, src, table):
    eye = a.camera()
    simple = a.subject(eye, a.projection(*a.MAPPING), a.TITLES)
    net = learn.restore("combined", config["combined"], config["trial"])
    reader = Writer(net, eye, palette((d.DATA / "pixels.npy").read_bytes()))
    classic = Volumes(reader, simple, src.joint)
    view = accelerate(classic, table)
    assert view.counts() == classic.counts()
    return classic, view


@torch.inference_mode()
def main(pin):
    if OUT.exists():
        raise FileExistsError(OUT)
    root = a.cpu()
    t = perf_counter()
    config = require(pin)
    src = a.plan.Sources()
    bank = timing.measurements(timing.OPTICS)
    reference, quick = restore(config, src, bank)
    data = sample(src)
    trace = Trace(len(data))
    with closing(a.plan.app.library()) as db:
        collection = a.Shelf(src.joint, db)
        results = timing.repeat(run(reference, collection), run(quick, collection), data, trace.project)
    details = trace.check()
    assert config == require(pin)
    approved = (
        results["steady"]
        and results["faster"]
        and not details["changed"]
        and read(timing.TARGET)["adopt"]
    )
    cost = produce.receipt_for_seal(root, t)
    write(
        OUT,
        dict(
            result=pin,
            access=OPENING,
            code={str(k): sha(k) for k in [d.CODE / "response_time.py", "equisymbol/strip_memory.py"]},
            execution=results,
            comparison=details,
            adopt=approved,
            weights=reference.counts(),
            cost=cost,
        ),
    )
    print("terminal", approved, details, cost, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
