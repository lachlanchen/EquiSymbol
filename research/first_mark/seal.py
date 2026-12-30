"""Authenticate every drawing against the admitted strip action, before grading."""

from collections import Counter
import math
import sys
from zipfile import ZipFile
from research.stream_camera import seal as packets
from research.continuing_ink import emit as prev
from equisymbol.first_mark import END, LIMIT
from . import study as s, emit
from .study import prior


def logmean(a, b):
    return max(a, b) + math.log1p(math.exp(-abs(a - b))) - math.log(2)


def replay(book, answer, mode):
    glyphs = []
    a = b = u = 0.0
    error = 0.0
    stop = None
    trace = answer["trace"]
    assert 0 < len(trace) <= LIMIT + 1
    for ind, x, y, z, r in trace:
        assert stop is None and ind in book.actions
        assert all(math.isfinite(t) and t <= 1e-5 for t in (x, y, z))
        assert 0 < r <= 1.000001
        if mode in ("stock", "adapted"):
            assert x == y == z and r == 1.0
        a += x
        b += y
        u += z
        error = max(error, abs(u - logmean(a, b)))
        assert error < 1e-6
        strip = book.actions[ind]
        assert bool(strip) == (ind != END)
        if not strip:
            stop = "eos"
        elif len(glyphs) + len(strip) > LIMIT:
            stop = "cap"
        else:
            glyphs.extend(book.cells[k] for k in strip)
    assert stop is not None and stop == answer["stop"]
    return tuple(glyphs), error


def match(original, current):
    assert original["stop"] == current["stop"]
    if original["stop"] == "unavailable":
        assert original["message"] == current["message"]
        return 0.0, 0
    for k in ("page", "question", "cuts", "query_cuts", "cuts_between_views"):
        assert original[k] == current[k], k
    keys = ("answer", "original", "boxes", "start", "end", "word", "turn", "previous")
    return abs(original["probability"] - current["probability"]), int(
        any(original[k] != current[k] for k in keys)
    )


def main(pin):
    start = s.start(
        "seal",
        s.path("read"),
        s.R / "emit.py",
        s.R / "seal.py",
        prior.path("read"),
        "research/stream_camera/seal.py",
    )
    doc = s.read("read", pin)
    _, book = s.curves()
    assert doc["alphabet"] == book.digest
    old = prior.read("read", doc["control"])
    assert doc["control"] == s.CONTROL and doc["screens"] == s.SCREENS
    _, pages = prev.inventory(doc["restore"], doc["screens"])
    originals = (x for x in prior.records(old, prev.ROWS) if x["group"] in s.TESTS)
    runtime = list(s.records(doc, emit.TIMES))
    assert len(runtime) == doc["batches"]
    keyed = {}
    for i, row in enumerate(runtime):
        assert row["seconds"] > 0 and 1 <= len(row["requests"]) <= emit.STEP
        for z in row["requests"]:
            key = tuple(z)
            assert key not in keyed
            keyed[key] = i
    bank = packets.bank()
    tally = {k: Counter() for k in s.RULES}
    seen = set()
    actions = Counter()
    maxlen = Counter()
    total = flips = 0
    err = prob = 0.0
    with ZipFile(s.W / emit.ART) as z:
        test = packets.Packets(z)
        for row, ref, request in zip(
            s.records(doc, emit.ROWS), originals, emit.requests(pages), strict=True
        ):
            q, view, i, page, question = request
            assert (q["id"], q["ordinal"], q["group"], view, i) == tuple(
                row[k] for k in ("id", "ordinal", "group", "trial", "source")
            )
            assert all(
                row[k] == ref[k] for k in ("id", "ordinal", "group", "trial", "source")
            )
            root = row["root"]
            change, flip = match(ref["root"], root)
            flips += flip
            prob = max(prob, change)
            test.one(
                root | dict(seconds=row["reader_s"]), page, question, view, 1, bank
            )
            assert set(row["arms"]) == set(emit.BY_VIEW[view])
            for key, reply in row["arms"].items():
                assert (q["id"], key) not in seen
                seen.add((q["id"], key))
                n = tally[key]
                n[reply["stop"]] += 1
                if root["stop"] == "unavailable":
                    assert reply == dict(stop="unavailable", seconds=0.0)
                    continue
                mode = emit.BY_VIEW[view][key]
                k = keyed.pop((q["ordinal"], key))
                t = runtime[k]
                assert k == reply["batch"] and t["mode"] == mode
                assert t["seconds"] / len(t["requests"]) == reply["seconds"]
                glyphs, residual = replay(book, reply, mode)
                err = max(err, residual)
                actions[k] += len(reply["trace"])
                maxlen[k] = max(maxlen[k], len(reply["trace"]))
                n["actions"] += len(reply["trace"])
                if glyphs:
                    assert test.check(reply, "answer", True).cells == glyphs
                    assert not reply["answer"]["unknown"]
                    n["marks"] += len(glyphs)
                else:
                    assert reply["answer"] is None
                    n["empty"] += 1
            total += 1
            if total % 500 == 0:
                print(total, round(err, 12), flush=True)
        assert not keyed
        assert (
            len(z.namelist()) == len(test.keys) == doc["packets"]
            and set(z.namelist()) == test.keys
        )
    for k, t in enumerate(runtime):
        assert actions[k] == t["actions"] and maxlen[k] == t["steps"]
    assert total == 3 * sum(s.GROUPS.values()) and len(seen) == 7 * sum(
        s.GROUPS.values()
    )
    s.finish(
        "seal",
        start,
        read=pin,
        inputs=total,
        answers=len(seen),
        matched=True,
        material=tally,
        path_error=err,
        root_score_delta=prob,
        root_answer_changes=flips,
        packets=test.n,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
