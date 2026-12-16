"""Emit each visual stream exactly once. Ground truth stays separate until closure."""

from __future__ import annotations

import sys
from itertools import islice
from collections import Counter
from time import perf_counter

import torch

from research.glyph_law import inputs as src, emit as parent
from research.glyph_law import continuations as loop
from research.glyph_law import continued_retention as retain, continued_translation as translate
from research.glyph_law.agreement import material as m, objective as o, fit
from research.glyph_law.emit import old
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows

SYSTEMS = ("shared", *m.ARMS)
DEST = m.PUBLIC / "fresh"
JOINT = DEST / "freeze.json"
CODE = (
    "research/glyph_law/agreement/emit.py",
    "research/glyph_law/agreement/fit.py",
    "research/glyph_law/continued_retention.py",
    "research/glyph_law/continued_translation.py",
)


def resolve(arm, pin):
    if arm == "shared":
        if pin != o.PARENT_FIT or parent.validated(arm, pin) != m.PARENT:
            raise ValueError("Unrecognized initial writer")
        return src.LOCAL / "shared/writer.safetensors", m.PARENT
    if not __debug__ or arm not in m.ARMS:
        raise ValueError("Choose a physical pen")
    r = m.PUBLIC / arm
    if sha(r / "fit.json") != pin:
        raise ValueError("Wrong external digest")
    report = read(r / "fit.json")
    binding = fit.contract(arm, report["trial"])
    assert all(report[k] == v for k, v in binding.items())
    assert report["schedule"] == read(o.PROBE)["design"]
    assert report["curve"] == sha(r / "curve.json")
    assert report["updates"] == report["schedule"]["updates"]
    assert not report["predictor"]["retained_for_inference"]
    file = m.HOME / arm / "writer.safetensors"
    assert sha(file) == report["weights"]
    return file, report["weights"]


STUDY = loop.Panel(m.PUBLIC, m.ARMS, m.PROTOCOL, CODE, resolve)


def path(arm):
    return m.HOME / "fresh" / (arm + ".jsonl.gz")


def binds(material):
    source = m.check(material)
    return dict(
        registered=m.PROTOCOL,
        material=material,
        questions=source["questions"],
        n=source["held"]["rows"],
        base=STUDY.declarative("retention"),
    )


def run(model, pin, counts):
    stream = iter(m.held(pin))
    cache = loop.cache_for(model)
    while batch := list(islice(stream, old.OPTIONS["lookahead"])):
        for v in old.compose(batch, model.writer, cache, None, None, None):
            assert v["call"] and v["visit"] is None and v["continuation"] is None
            old.tally(counts, v["call"])
            yield v


def verify(arm, pin, binding):
    f = DEST / (arm + ".json")
    if arm not in SYSTEMS or not pin or sha(f) != pin:
        raise ValueError("No secure receipt")
    r = read(f)
    assert r["binding"] == binding and r["arm"] == arm
    assert r["weights"] == resolve(arm, r["release"])[1]
    if arm != "shared":
        assert read(m.PUBLIC / arm / "fit.json")["material"] == binding["material"]
    parent.limits(r["cost"])
    totals = Counter()
    n = 0
    for q, x in zip(m.held(binding["material"]), load_rows(path(arm), r["file"]), strict=True):
        assert q.uid == x["uid"] and q.limit == 24
        answer = old.record.read(q.page, x["call"])
        assert old.record.write(q.page, answer) == x["call"]
        assert x["visit"] is None and x["continuation"] is None
        old.tally(totals, x["call"])
        n += 1
    assert totals == r["events"] and n == binding["n"]
    return r


def fresh(arm, seal, material):
    start = perf_counter()
    src.bounds(16, True)
    if arm not in SYSTEMS or path(arm).exists() or (DEST / (arm + ".json")).exists() or JOINT.exists():
        raise ValueError("Preserve existing observations")
    binding = binds(material)
    file, digest = resolve(arm, seal)
    loop.precision()
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        begin = old.energy(owner.gpus)
        model, parameters = loop.writer(file, digest, owner.device)
        torch.cuda.synchronize()
        init = perf_counter() - start
        events = Counter()
        h = save_rows(path(arm), run(model, material, events))
        torch.cuda.synchronize()
        cost = old.resources(start)
        end = old.energy(owner.gpus)
        parent.limits(cost)
        assert binds(material) == binding
        record = DEST / (arm + ".json")
        write(
            record,
            dict(
                arm=arm,
                binding=binding,
                release=seal,
                weights=digest,
                file=h,
                events=dict(events),
                parameters=parameters,
                init=init,
                cost=cost,
                opening=begin,
                closing=end,
                board_joules=loop.base.joules(begin, end),
            ),
        )
        signal = sha(record)
        verify(arm, signal, binding)
        print("terminal", signal, arm, flush=True)


def validate(material, receipts):
    if tuple(receipts) != SYSTEMS:
        raise ValueError("Require all four visual writers in order")
    binding = binds(material)
    reports = {a: verify(a, v, binding) for a, v in receipts.items()}
    assert all(r["parameters"] == reports["shared"]["parameters"] for r in reports.values())
    return binding, reports


def seal_fresh(material, *signatures):
    src.bounds(8, False)
    if JOINT.exists():
        raise FileExistsError(JOINT)
    receipts = dict(zip(SYSTEMS, signatures, strict=True))
    binding, _ = validate(material, receipts)
    write(JOINT, dict(binding=binding, arms=receipts))
    print("terminal", sha(JOINT), flush=True)


def closure(pin):
    if not __debug__ or sha(JOINT) != pin:
        raise ValueError("Missing fresh signatures")
    r = read(JOINT)
    material = r["binding"]["material"]
    binding, reports = validate(material, r["arms"])
    assert binding == r["binding"]
    return material, reports


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "read":
        retain.assess(STUDY, *args)
    elif cmd == "collect":
        retain.collect(STUDY, *args)
    elif cmd == "translate":
        translate.assess(STUDY, m.HOME, *args)
    elif cmd == "fresh":
        fresh(*args)
    elif cmd == "combine":
        seal_fresh(*args)
    elif cmd == "seal":
        STUDY.join(*args)
    else:
        STUDY.generation(cmd, *args)
