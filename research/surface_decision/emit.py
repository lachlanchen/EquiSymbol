"""Choose physical rectangles before either answer or polygon access."""

from __future__ import annotations

from collections import Counter
import sys
from time import perf_counter_ns as clock
from zipfile import ZipFile
import numpy as np

from equisymbol.visual_dialogue import surface_decision as law
from research.bilingual_evidence import (
    access,
    edition,
    frame,
    source,
    study as est,
    write,
)
from research.conditional_ink import emit as observed
from research.fallible_writing import study as earlier
from . import native, study as s
from .study import c

RAW = "issued.jsonl.gz"
BASE = ("question", "corrected", "combined")
FIELDS = (*BASE, "question_foreign", "combined_foreign")
ARMS = (*FIELDS, *(k + tail for k in BASE for tail in ("_same", "_top")))


def frozen(plan, proof, fixed, field, prior):
    assert (
        plan == s.PINS[str(s.A / "protocol.md")]
        and proof == s.PINS[str(s.A / "proof.json")]
    )
    rows, series, one = access.seal.closed(fixed)
    other, dense, two = access.learned.closed(field)
    receipt, three = earlier.read("seal", prior)
    if not (
        receipt["verified"]
        and receipt["no_test_reference"]
        and receipt["fixed"] == fixed
        and receipt["field"] == field
        and receipt["cases"] == len(rows) == est.N
        and rows == other
        and dense["writer"] == c.read(est.path("seal"), fixed)["writer"]
    ):
        raise ValueError("Incomplete predecessor or different fields")
    add = s.bind(
        s.R / "emit.py",
        est.R / "access.py",
        est.R / "frame.py",
        est.R / "source.py",
        est.R / "edition.py",
        est.R / "write.py",
        "research/conditional_ink/emit.py",
        "research/fallible_writing/study.py",
        c.M / "conditional_map.py",
    )
    h = one | two | three | add
    assert all(bundle.items() <= h.items() for bundle in (one, two, three, add))
    return rows, series, dense, h


def inputs(rows, series, dense):
    writer = write.answers(rows, series[0])
    n = 0
    for batch, path in frame.groups(observed.PATH, rows, dense, pixels=True):
        with ZipFile(path) as z:
            for item in batch:
                i = item["ordinal"]
                r, reply = rows[i], writer[i]
                frame.aligned(r, reply)
                assert i == n and reply["packet"] == item["answer"]
                assert (
                    item["donor"] == r["donor"]
                    and item["foreign"] == writer[r["donor"]]["packet"]
                )
                d = observed.arrays(z, i, item["arrays"])
                assert len(d["ids"]) == item["sites"] and (np.diff(d["ids"]) > 0).all()
                n += 1
                yield r, reply, item, d
    assert n == len(rows) == len(writer)


def decide(solver, d, raw, pic, record):
    fields = observed.scores(d)
    boxes = d["boxes"]
    photo = observed.Original(pic)
    arms = {}
    times = Counter()
    for k in FIELDS:
        f = fields[k]
        spelling = (
            dict(text="", stop="position", complete=False)
            if k.startswith("question")
            else dict(
                text=record["text"] or "", stop=record["stop"], complete=record["valid"]
            )
        )
        a = clock()
        picked = solver.compare(boxes, f)
        times[k] += clock() - a

        def location(i):
            return dict(choice=i, **photo.take(boxes[i]))

        a = clock()
        i = int(np.argmax(f))
        times["peak"] += clock() - a
        first = location(i)
        if first != raw[k]:
            raise ValueError(f"Peak disagrees with original output for {k}")
        arms[k] = dict(
            **location(picked.index),
            **spelling,
            mass=picked.support,
            total=picked.total,
            tests=picked.tests,
        )
        if k in BASE:
            a = clock()
            same = law.identical(law.prepare(boxes, f))
            times["equal"] += clock() - a
            arms[k + "_top"] = dict(**first, **spelling)
            arms[k + "_same"] = dict(
                **location(same.index), **spelling, mass=same.support, total=same.total
            )
    assert set(arms) == set(ARMS)
    return arms, dict(times)


def main(plan, proof, fixed, field, prior):
    t = s.begin("emit")
    rows, series, dense, h = frozen(plan, proof, fixed, field, prior)
    solver = native.Solver()
    counts, times = Counter(), Counter()

    def stream():
        with ZipFile(edition.original("test.zip")) as z:
            for r, reply, raw, d in inputs(rows, series, dense):
                i = r["ordinal"]
                arms, ns = decide(
                    solver, d, raw["arms"], source.photo(z, r), reply["record"]
                )
                sites = raw["sites"]
                counts.update(
                    questions=1,
                    sites=sites,
                    all_pairs=len(FIELDS) * sites * (sites - 1) // 2,
                    comparisons=sum(arms[k]["tests"] for k in FIELDS),
                )
                times.update(ns)
                yield dict(
                    **frame.record(r),
                    language=r["language"],
                    donor=r["donor"],
                    sites=sites,
                    arrays=raw["arrays"],
                    writer=reply["packet"],
                    other=raw["foreign"],
                    arms=arms,
                    ns=ns,
                )
                if (i + 1) % 250 == 0:
                    print(i + 1, counts["sites"], times["question"] * 1e-9, flush=True)

    pin = c.rows(s.W / RAW, stream())
    assert counts["questions"] == est.N
    s.publish(
        "emit",
        t,
        h,
        plan=plan,
        proof=proof,
        fixed=fixed,
        field=field,
        prior=prior,
        issued=pin,
        counts=dict(counts),
        ns=dict(times),
        arms=list(ARMS),
        no_test_reference=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
