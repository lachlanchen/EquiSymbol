"""Test two equivalent executions on training pictures before timing any test page."""

from __future__ import annotations
from time import perf_counter
from collections import Counter
import sys

import torch
import numpy as np

from research.stream_runtime import job
from research.train_stream_corpus import energy
from equisymbol import visual_quotation as q, visual_calibration as v
from equisymbol import alphabet_tiles as old, quotation_tiles as new
from . import profile, fit as f
from .fit import c, train, emit


def files():
    return c.ENGINE(
        f.HERE / "profile.py",
        f.HERE / "probability.py",
        "equisymbol/quotation_tiles.py",
        "equisymbol/visual_quotation.py",
        "equisymbol/alphabet_tiles.py",
        "equisymbol/phrase_system.py",
        "equisymbol/reading_session.py",
        "equisymbol/visual_cache.py",
        "equisymbol/page_flow.py",
        "equisymbol/alphabet_attention.py",
        "equisymbol/uncertain_page.py",
    )


def reader(model, pin, stream):
    return q.Reader(model, v.Filter.load(f.FIT, pin), stream=stream)


def probe(m, n, count, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)

    def panel(rows):
        x = torch.randn((rows, 256), device=device, generator=g)
        return torch.nn.functional.normalize(x).half().contiguous()

    k = panel(n)
    x = panel(m)
    # A tied winner across the beginning and end, an exact gap, a
    # repeated queried shape, an unregistered one and a partial tile.
    k[-1] = k[1]
    x[0] = k[1]
    gap = torch.zeros(m, dtype=torch.bool, device=device)
    gap[-1] = True
    query = torch.arange(count, device=device) % n
    query[-2] = 1
    keep = torch.ones_like(query, dtype=torch.bool)
    keep[-1] = False
    slots = torch.arange(n, device=device)
    args = (
        x,
        k,
        k[:, :128].contiguous(),
        torch.tensor(34.0, device=device),
        slots,
        gap,
        query,
        keep,
        0.45,
    )
    raw, win, mean = old.contract(*args)
    less, which, empty = new.contract(*args)
    assert (
        int(which[0]) == 1
        and which[-1] == 0
        and less[2, -1] == 1.0
        and torch.all(less[-1] == 0)
    )
    assert mean.shape == (m, 128) and empty.shape == (m, 0)
    return dict(
        m=m,
        n=n,
        q=count,
        before=old.scratch(m, n),
        after=new.scratch(m, n),
        winner=torch.equal(win, which),
        exact=torch.equal(raw, less),
        max_delta=float((raw - less).abs().max()),
    )


def delta(a, b):
    return dict(
        dimensions=len(a.field) == len(b.field),
        marks=a.question == b.question,
        boxes=np.array_equal(a.field.boxes, b.field.boxes),
        choices=np.array_equal(a.field.choices, b.field.choices),
        confidence=np.array_equal(a.field.confidence, b.field.confidence),
        layout=np.array_equal(a.structure, b.structure),
        keys=np.array_equal(a.keys, b.keys),
        head=torch.equal(a.head, b.head),
        optics=torch.equal(a.optics, b.optics),
    )


def check(engine, view, group, rule):
    result = q.decide(view, engine.attention, group, rule.cuts)
    r = result.verdict.proposal
    return (
        result.scores,
        result.choices,
        r.left,
        r.right,
        emit.serialize(r.evidence),
        emit.serialize(r.visual),
    )


def verify(engine, fast, samples):
    differences = Counter()
    for lang, raw, prompt in samples:
        before = engine.observe(prompt, raw)
        after, group = fast.observe(prompt, raw)
        assert before.head is not None and after.head is not None
        for name, ok in delta(before, after).items():
            if not ok:
                differences[name] += 1
        assert group == fast.rule.assign(before.question)
        if check(engine, before, group, fast.rule) != check(
            engine, after, group, fast.rule
        ):
            differences["output"] += 1
    return dict(differences)


def validate(meta, pin, prof):
    c.PIN(f.OUT / "profile.json", prof)
    if (meta["fit"], meta["profile"], meta["files"]) != (pin, prof, files()):
        raise ValueError("Wrong qualification")
    if not meta["qualified"]:
        raise ValueError("Training pictures differ")
    return meta["stream"]


@torch.inference_mode()
def main(pin, prof):
    t = perf_counter()
    root = c.bounds(20, True)
    f.release(pin)
    dest = f.OUT / "probability.json"
    if dest.exists():
        raise FileExistsError(dest)
    c.PIN(f.OUT / "profile.json", prof)
    original = profile.open_profiles()
    binding = files()
    book = train.release(f.SCALE)
    with job(0.94) as work:
        start = energy(work.gpus)
        profile.setup()
        engine, config = emit.install("reader", f.SCALE, book, work.device)
        cases = [(3, 60, 19), (32, 513, 64), (45, 1109, 68), (65, len(engine.keys), 71)]
        synth = [probe(*sh, i, work.device) for i, sh in enumerate(cases)]
        fast = reader(engine, pin, True)
        dif = verify(engine, fast, original)
        stream = not dif and all(r["exact"] and r["winner"] for r in synth)
        control = (
            None if stream else verify(engine, reader(engine, pin, False), original)
        )
        accepted = stream or not control
        n = len(engine.keys)
        cost = train.usage(root, t, work, start)
    rec = dict(
        fit=pin,
        profile=prof,
        files=binding,
        cases=synth,
        marks=n,
        train=len(original),
        config=config,
        compact=dif,
        control=control,
        stream=stream,
        qualified=accepted,
        cost=cost,
    )
    assert accepted and validate(rec, pin, prof) == stream
    c.write(dest, rec)
    print(dif, control, stream, accepted, f.sha(dest))


if __name__ == "__main__":
    main(*sys.argv[1:])
