"""Independently evaluate every action under each truncated distribution."""

from __future__ import annotations

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from research.bilingual_evidence import (
    edition,
    source,
    frame,
    study as est,
    seal as original,
)
from research.conditional_ink import seal as archived
from . import emit, native, study as s
from .study import c

PROBES = "support.jsonl.gz"


def best(support, logits):
    indices = np.flatnonzero(support == support.max())
    return int(indices[logits[indices].argmax()]), len(indices)


def collisions(boxes, weights):
    # Compute q on the set of literal printed rectangles, retaining source order.
    index = {}
    number = np.fromiter(
        (index.setdefault(x.tobytes(), len(index)) for x in boxes),
        dtype=np.int64,
        count=len(boxes),
    )
    sums = np.zeros((len(index), weights.shape[1]), dtype=np.int64)
    np.add.at(sums, number, weights)
    return sums[number]


def audit(solver, raw, d, pixels, record, arms):
    if sorted(arms) != sorted(emit.ARMS):
        raise ValueError("One or more answers missing")
    seen = {}
    sites = d["boxes"]
    story = archived.combination(d)
    fields = [story[k] for k in emit.FIELDS]
    table, weights = solver.distribute(sites, fields)
    eq = collisions(sites, weights)
    totals = weights.sum(axis=0)
    assert (table >= eq).all() and (table <= totals).all() and (weights >= 0).all()
    assert (weights.max(axis=0) == 2**48).all()
    tests = 0
    checks = {}
    for j, k in enumerate(emit.FIELDS):
        f = fields[j]
        m = table[:, j]
        identical = eq[:, j]
        n = len(m)
        t = int(totals[j])
        first = int(f.argmax())
        assert raw[k]["choice"] == first
        winner, ties = best(m, f)
        modes = {k: winner}
        if k in emit.BASE:
            modes[k + "_top"] = first
            modes[k + "_same"] = best(identical, f)[0]
        for name, i in modes.items():
            hit = arms[name]
            assert hit["choice"] == i and hit["box"] == sites[i].tolist()
            if name.endswith("_top"):
                assert hit["glyph"] == raw[k]["glyph"] and raw[k]["box"] == hit["box"]
            else:
                goal = identical if name.endswith("_same") else m
                assert hit["mass"] == int(goal[i]) and hit["total"] == t
            if k.startswith("question"):
                text, stop, done = "", "position", False
            else:
                text, stop, done = record["text"] or "", record["stop"], record["valid"]
            assert (hit["text"], hit["stop"], hit["complete"]) == (text, stop, done)
            original.verify_crop(pixels, hit, seen)
        assert 0 <= arms[k]["tests"] <= n * (n - 1)
        tests += arms[k]["tests"]
        checks[k] = dict(
            total=t,
            winner=int(m[winner]),
            peak=int(m[first]),
            ties=ties,
            peak_weight=int(weights[first, j]),
            winner_weight=int(weights[winner, j]),
            literal=int(m[modes[k + "_same"]]) if k in emit.BASE else None,
        )
    return len(seen), tests, checks


def main(pin):
    t = s.begin("seal")
    meta, h = s.read("emit", pin)
    assert meta["no_test_reference"] and meta["arms"] == list(emit.ARMS)
    rows, series, dense, guard = emit.frozen(
        *(meta[k] for k in ("plan", "proof", "fixed", "field", "prior"))
    )
    assert guard.items() <= h.items()
    solver = native.Solver()
    times = Counter()
    counts = Counter()
    unique = 0

    def stream():
        nonlocal unique
        issued = c.consume(s.W / emit.RAW, meta["issued"])
        with ZipFile(edition.original("test.zip")) as z:
            for (r, reply, item, d), out in zip(
                emit.inputs(rows, series, dense), issued, strict=True
            ):
                frame.aligned(r, out)
                assert out["donor"] == r["donor"] and out["language"] == r["language"]
                assert (
                    out["writer"] == item["answer"] and out["other"] == item["foreign"]
                )
                assert out["arrays"] == item["arrays"] and out["sites"] == item["sites"]
                distinct, checks, probe = audit(
                    solver,
                    item["arms"],
                    d,
                    np.asarray(source.photo(z, r)),
                    reply["record"],
                    out["arms"],
                )
                unique += distinct
                sites = out["sites"]
                counts.update(
                    questions=1,
                    sites=sites,
                    comparisons=checks,
                    all_pairs=len(emit.FIELDS) * sites * (sites - 1) // 2,
                )
                times.update(out["ns"])
                yield dict(**frame.record(r), supports=probe)
                if counts["questions"] % 500 == 0:
                    print(counts["questions"], counts["sites"], flush=True)

    probes = c.rows(s.W / PROBES, stream())
    assert (
        counts == meta["counts"]
        and counts["questions"] == est.N
        and times == meta["ns"]
    )
    b = h | s.bind(
        s.R / "seal.py", est.R / "seal.py", "research/conditional_ink/seal.py"
    )
    s.publish(
        "seal",
        t,
        b,
        emission=pin,
        **{k: meta[k] for k in ("fixed", "field", "prior", "issued", "plan", "proof")},
        cases=counts["questions"],
        counts=dict(counts),
        supports=probes,
        crops=est.N * len(emit.ARMS),
        distinct_boxes_within_question=unique,
        verified=True,
        no_test_reference=True,
    )


def close(pin):
    meta, b = s.read("seal", pin)
    if not (
        meta["verified"]
        and meta["cases"] == est.N
        and meta["no_test_reference"]
        and meta["crops"] == est.N * len(emit.ARMS)
    ):
        raise ValueError("Missing issued questions")
    issued = list(c.consume(s.W / emit.RAW, meta["issued"]))
    probes = list(c.consume(s.W / PROBES, meta["supports"]))
    assert len(issued) == len(probes) == est.N
    for r, p in zip(issued, probes, strict=True):
        frame.aligned(r, p)
    return meta, b, issued, probes


if __name__ == "__main__":
    main(*sys.argv[1:])
