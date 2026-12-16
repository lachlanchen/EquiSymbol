"""Recover every visual answer and the normalized interval distribution."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import sys
from time import perf_counter
from zipfile import ZipFile


from research import grade_stream_glance as previous
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from . import emit

RESULT = emit.PUBLIC / "verified.json"
FILES = sorted(
    set(
        [
            *previous.BOUND,
            "research/pooled_reader/verify.py",
            "research/grade_stream_glance.py",
            "research/grade_stream_page_quotation.py",
        ]
    )
)


def replay(pin):
    doc, rows = emit.frozen(pin)
    enough = set()
    totals = Counter()
    drift = 0.0
    with ExitStack() as stack:
        pics = stack.enter_context(ZipFile(emit.DEST / "answers.zip"))
        handles = {
            name: stack.enter_context((emit.DEST / (name + ".logits")).open("rb")) for name in emit.NAMES
        }
        for i, (r, (s, q, p)) in enumerate(zip(rows, emit.prior.requests(), strict=True), 1):
            assert r == dict(**s, arms=r["arms"], scores=r["scores"])
            assert q.fingerprint == s["q_pixels"] and p.fingerprint == s["p_pixels"]
            assert tuple(r["scores"]) == tuple(r["arms"]) == emit.NAMES
            for name, answer in r["arms"].items():
                assert name == answer["arm"]
                n, ties, error = previous.check(pics, p, answer, handles, r)
                totals.update(legal=n, returns=1, top_ties=int(ties > 1))
                enough.add(answer["rgba"])
                drift = max(drift, error)
            if i % 1024 == 0:
                print("checked", i, flush=True)
        assert not any(file.read(1) for file in handles.values())
        assert enough == set(pics.namelist()) and len(pics.namelist()) == len(enough) == doc["distinct"]
    assert i == doc["requests"] == 6752 and all(totals[k] == n for k, n in doc["counts"].items())
    return dict(
        responses=pin,
        totals=dict(totals),
        max_probability_error=drift,
        request_count=i,
        distinct=len(enough),
    )


def code():
    return {k: sha(k) for k in FILES}


def checked(pin, seal):
    if sha(RESULT) != seal:
        raise ValueError("Require physical recount")
    doc = read(RESULT)
    assert (
        doc["code"] == code()
        and doc["responses"] == pin
        and doc["totals"]["returns"] == 6752 * len(emit.NAMES)
    )
    return emit.frozen(pin)


def main(pin):
    t = perf_counter()
    c = cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    initial = code()
    record = replay(pin)
    assert code() == initial
    write(RESULT, dict(**record, code=initial, cost=receipt(c, t)))
    print(record["totals"], sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
