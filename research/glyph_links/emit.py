"""Record actual pictured replies for both transfer conditions."""

from collections import Counter
from hashlib import sha256
from itertools import islice
import os
import sys
from time import perf_counter

import torch
from research.glyph_composition import produce as g
from research.one_field import common as c
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from research.drawing_order.emit import compact
from equisymbol.glyph_links import LinkedWriter
from . import train as t
from .sources import s, PUBLIC, HOME, CODE, DATA

FREEZE = PUBLIC / "freeze.json"
REPLIES = HOME / "replies.jsonl.gz"
TOTAL = 6144 * len(t.ARMS)


def binding(trial, *ends):
    old = g.certified(s.RELEASE)
    spec = s.check.read(t.TRIAL, trial)
    b = t.bind(spec["bindings"]["source"])
    first = s.check.read(
        s.PUBLIC / "freeze.json", "8089e143b6d59c85c2a99cc781b0ed815bf28c56ce3ab5e62ef6e464fd2b3856"
    )
    fits = dict(zip(t.ARMS, ends, strict=True))
    for arm, pin in fits.items():
        f, folder = t.paths(arm)
        card = s.check.read(f, pin)
        assert card["job"] == t.config(arm, trial) and card["step"] == t.STEPS
        s.check.check(folder / "weights.safetensors", card["weights"])
    return dict(
        training=b,
        original_order=first["order"],
        trial=trial,
        models=fits,
        previous=old["bindings"],
        sealed=s.RELEASE,
        code={
            str(k): sha(k)
            for k in (
                CODE / "emit.py",
                s.CODE / "emit.py",
                "research/glyph_composition/produce.py",
                "research/emit_ilm_refinement.py",
                "equisymbol/strip_writer.py",
            )
        },
    )


def outputs(source, writers, counts, times, initial):
    for changed, cases in ((True, s.requests(source, DATA)), (False, s.a.cases(source))):
        n = 0
        while group := list(islice(cases, 96)):
            rows = []
            for i in range(0, len(group), 32):
                rows.extend(compact(writers, group[i : i + 32], changed, counts, times))
            for r, results in zip(group, rows, strict=True):
                assert tuple(results) == t.ARMS
                s.a.describe(initial[int(changed)], r)
                yield dict(reworded=changed, query=r.key(), results=results)
            n += len(group)
            if n % 384 == 0:
                print("writing", changed, n, dict(times), flush=True)
        assert n == (1024 if changed else 5120)


def audit(path, pin, order):
    h = [sha256(), sha256()]
    total = 0
    for i, r in enumerate(load_rows(path, pin)):
        changed = i < 1024
        assert r["reworded"] == changed and tuple(r["results"]) == t.ARMS
        total += len(r["results"])
        h[int(changed)].update(repr(tuple(r["query"].items())).encode() + b"\n")
    assert i == 6143 and total == TOTAL and [k.hexdigest() for k in h] == order
    return total


def emit(trial, *pins):
    root, t0 = c.setup([FREEZE, REPLIES], cpu=False)
    b = binding(trial, *pins)
    g.prior.extract.verify(b["previous"]["export"])
    s.d.verify(s.fit.TRAIN)
    src = s.a.plan.Sources()
    with job(0.70) as run, torch.inference_mode():
        assert run.world == 1
        start = energy(run.gpus)
        cam = g.camera(device=run.device)
        lits = g.palette((s.d.DATA / "pixels.npy").read_bytes())
        models = {name: t.restore(name, pin, trial, run.device) for name, pin in b["models"].items()}
        writers = {k: LinkedWriter(v, cam, lits) for k, v in models.items()}
        torch.cuda.synchronize()
        ready = perf_counter() - t0
        counts = {k: Counter() for k in t.ARMS}
        times = Counter()
        traces = [sha256(), sha256()]
        fingerprint = save_rows(REPLIES, outputs(src, writers, counts, times, traces))
        order = [h.hexdigest() for h in traces]
        assert order == b["original_order"] and order[0] == b["previous"]["order"]
        n = audit(REPLIES, fingerprint, order)
        assert binding(trial, *pins) == b
        cost = measured(root, t0, run, start)
        assert cost["allocated"] < 19 * 2**30
        write(
            FREEZE,
            dict(
                bindings=b,
                answers=n,
                requests=6144,
                order=order,
                records=fingerprint,
                ready=ready,
                counts=counts,
                times=times,
                cost=cost,
                unit=os.environ["INVOCATION_ID"],
            ),
        )
        print("sealed", n, sha(FREEZE), flush=True)


def verify(pin):
    q = s.check.read(FREEZE, pin)
    b = q["bindings"]
    assert binding(b["trial"], *(b["models"][k] for k in t.ARMS)) == b
    assert (
        q["answers"] == audit(REPLIES, q["records"], q["order"]) == TOTAL
        and q["order"] == b["original_order"]
        and q["order"][0] == b["previous"]["order"]
    )
    return q


if __name__ == "__main__":
    os.umask(0o077)
    emit(*sys.argv[1:])
