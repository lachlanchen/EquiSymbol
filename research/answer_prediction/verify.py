"""Check complete visual decisions and bound the influence of the learned keys."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from research import grade_stream_glance as previous
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from . import emit

RESULT = emit.PUBLIC / "verified.json"
FILES = sorted(
    set(
        [
            *previous.BOUND,
            "research/answer_prediction/verify.py",
            "research/grade_stream_glance.py",
            "research/grade_stream_page_quotation.py",
        ]
    )
)


class Capture:
    def __init__(self, handle):
        self.handle = handle

    def read(self, n):
        raw = self.handle.read(n)
        assert len(raw) == n
        self.array = np.frombuffer(raw, dtype="<f4").reshape(-1, 96)
        return raw


def contribution(on, off):
    assert on.shape == off.shape and np.array_equal(np.isfinite(on), np.isfinite(off))
    legal = np.isfinite(on)
    difference = on[legal].astype(np.float64) - off[legal]
    bound = float(np.abs(difference).max())
    assert bound <= 8 + 1e-4
    i, d = divmod(int(off.argmax()), 96)
    j, e = divmod(int(on.argmax()), 96)
    starts = np.arange(len(on))[:, None]
    ends = starts + np.arange(96)
    # Maximum adverse swing per changed endpoint is two cosines times four.
    debit = 8 * ((starts != i).astype(np.int8) + (ends != i + d))
    safe = off.astype(np.float64) + debit
    safe[i, d] = -np.inf
    forced = bool(off[i, d] > safe.max() + 1e-4)
    moved = (i, d) != (j, e)
    assert not forced or not moved
    assert off[i, d] - off[j, e] <= debit[j, e] + 1e-4
    ties = bool((off == off[i, d]).sum() > 1 or (on == on[j, e]).sum() > 1)
    return dict(
        questions=1,
        changed=int(moved),
        certified=int(forced),
        tied_changes=int(moved and ties),
        one_end=int(moved and (i == j or i + d == j + e)),
    ), bound


def replay(pin):
    doc, rows = emit.frozen(pin)
    enough = set()
    totals = Counter()
    drift = bound = 0.0
    deltas = {m: Counter() for m in emit.train.MODES}
    with ExitStack() as stack:
        pics = stack.enter_context(ZipFile(emit.DEST / "answers.zip"))
        handles = {
            name: stack.enter_context((emit.DEST / (name + ".logits")).open("rb")) for name in emit.NAMES
        }
        streams = {name: Capture(file) for name, file in handles.items()}
        for i, (r, (s, q, p)) in enumerate(zip(rows, emit.prior.requests(), strict=True), 1):
            assert r == dict(**s, arms=r["arms"], scores=r["scores"])
            assert q.fingerprint == s["q_pixels"] and p.fingerprint == s["p_pixels"]
            assert tuple(r["scores"]) == tuple(r["arms"]) == emit.NAMES
            for name, answer in r["arms"].items():
                assert name == answer["arm"]
                n, ties, error = previous.check(pics, p, answer, streams, r)
                totals.update(legal=n, returns=1, top_ties=int(ties > 1))
                enough.add(answer["rgba"])
                drift = max(drift, error)
            for name in deltas:
                record, b = contribution(streams[name].array, streams[name + emit.OFF].array)
                deltas[name].update(record)
                bound = max(bound, b)
            if i % 1024 == 0:
                print("checked", i, flush=True)
        assert not any(file.read(1) for file in handles.values())
        assert enough == set(pics.namelist()) and len(pics.namelist()) == len(enough) == doc["distinct"]
    assert i == doc["requests"] == 6752 and all(totals[k] == n for k, n in doc["counts"].items())
    return dict(
        responses=pin,
        totals=dict(totals),
        contribution=deltas,
        max_abs_shift=bound,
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
    assert doc["code"] == code() and doc["responses"] == pin and doc["totals"]["returns"] == 6752 * 6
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
