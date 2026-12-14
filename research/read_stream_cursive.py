"""Read the same saved drawings twice, holding each lookup fixed.

The compact interpreter also performed the lookup during generation.
The measurement reader is a second reading of that very same final page.
"""

from __future__ import annotations
from collections import Counter
from contextlib import closing, nullcontext
from functools import lru_cache
from time import perf_counter
import sys

from radial import stream_cursive_desk as pen
from research import stream_written_cases as plan, audit_stream_written_sources as sweep
from research import emit_stream_cursive as raw, read_stream_written_answers as prior
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

CODE = ("research/read_stream_cursive.py", "research/read_stream_written_answers.py")
READERS = ("self", "teacher")
CONTROL = "b3d774303cd9de8a3b94ad56f8b4b7fdde06a62e500d9b9681cda1a934bf9883"


def target(arm):
    return raw.folder(arm) / "interpretation.json"


def output(arm, suite):
    if suite not in plan.SUITES:
        raise ValueError("Invalid suite")
    return raw.directory(arm) / (suite + ".read.jsonl.gz")


def bindings(arm, freeze):
    return dict(
        arm=arm,
        predictions=freeze,
        control=CONTROL,
        sources=sweep.TRANSFER,
        code={k: sha(k) for k in CODE},
        display=prior.DISPLAY,
    )


def two(answer, readers, known):
    views = {k: prior.inspect(answer, v, known) for k, v in readers.items()}
    a, b = views.values()
    for k in (
        "actions",
        "valid",
        "hash",
        "cells",
        "stop",
        "images",
        "positions",
        "controls",
        "emissions",
        "lifted",
    ):
        if a[k] != b[k]:
            raise ArithmeticError("The two readers saw different answers")
    return views


def results(arm, suite, registry, source, readers, known, events):
    queries = sweep.verify(suite, source.cases(suite, sweep.TRANSFER), registry)
    with closing(plan.app.library()) if suite == "search" else nullcontext() as shelf:
        for q, item in zip(queries, raw.saved(arm, suite, registry), strict=True):
            if q.uid != item["uid"]:
                raise ValueError("Source order")
            first = prior.recover(q, item["call"])
            primary = first
            visit = lookup = None
            if shelf is not None and first is not None:
                visit, follow = source.retrieve(q, first, readers["self"], shelf)
                if visit != item["visit"] or (follow is None) != (item["continuation"] is None):
                    raise ValueError("Different lookup")
                if follow is not None:
                    primary = prior.recover(follow, item["continuation"])
                    lookup = two(first, readers, known)
            views = two(primary, readers, known)
            a, b = views.values()
            events.update(
                rows=1,
                drawn=a["emissions"],
                returned=a["lifted"],
                unnamed=len(a["images"]),
                text_equal=int(a["raw"] == b["raw"]),
                uncertain=a["low"],
                teacher_uncertain=b["low"],
            )
            events["end_" + a["stop"]] += 1
            if visit:
                events["lookup_" + visit["status"]] += 1
            yield dict(uid=q.uid, visit=visit, request=lookup, answer=views)


def authenticated(arm, pin):
    if not __debug__ or sha(target(arm)) != pin:
        raise ValueError("External readout receipt required")
    note = read(target(arm))
    b = note["bindings"]
    if b != bindings(arm, b["predictions"]) or set(note["outputs"]) != set(plan.SUITES):
        raise ValueError("Altered readout ledger")
    spec, registry = raw.live(arm, b["predictions"], verify_weights=True)
    for name, entry in note["outputs"].items():
        if sha(output(arm, name)) != entry["sha256"] or len(registry[name]) != entry["counts"]["rows"]:
            raise ValueError("Incomplete dual readout")
    if note["model"] != spec["model"]:
        raise ValueError("Different actor")
    return note, registry


def responses(suite, record, registry, reader):
    if reader not in READERS:
        raise ValueError("Unknown reader")
    source = output(record["bindings"]["arm"], suite)
    iterator = load_rows(source, record["outputs"][suite]["sha256"])
    for row, case in zip(iterator, registry[suite], strict=True):
        assert row["uid"] == case["uid"]
        yield dict(
            uid=row["uid"],
            visit=row["visit"],
            request=None if row["request"] is None else row["request"][reader],
            answer=row["answer"][reader],
        )


def main(arm, freeze):
    start = perf_counter()
    root = cpu()
    spec, registry = raw.live(arm, freeze, verify_weights=True)
    if target(arm).exists():
        raise FileExistsError(target(arm))
    prior.controls(CONTROL)
    bind = bindings(arm, freeze)
    mine = pen.Writer.load(arm, spec["fit"])
    teacher = pen.w.visual.Interpreter.load(spec["interpreter"])
    readers = dict(zip(READERS, (mine, teacher), strict=True))
    pages = plan.Sources()
    known = lru_cache(maxsize=16384)(pages.joint.known)
    checks = {}
    for name in plan.SUITES:
        t = perf_counter()
        events = Counter()
        digest = save_rows(
            output(arm, name), results(arm, name, registry, pages, readers, known, events)
        )
        assert events["rows"] == len(registry[name])
        checks[name] = dict(sha256=digest, counts=dict(events), seconds=perf_counter() - t)
        print(name, events["rows"], round(perf_counter() - t, 2), flush=True)
    assert spec == raw.live(arm, freeze)[0] and bind == bindings(arm, freeze)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        target(arm),
        dict(bindings=bind, outputs=checks, model=spec["model"], teacher=teacher.weights, cost=cost),
    )
    print(arm, sha(target(arm)), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
