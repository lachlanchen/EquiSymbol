"""Prove every returned prefix can be closed and compare to available full expansions."""

from collections import Counter
import math
from hashlib import sha256
import struct
import sys
import numpy as np
from research.bilingual_evidence import frame
from . import study as s, emit, fit
from .study import c


def maximum(base, order, values):
    return min(zip(order, values, strict=True), key=lambda pair: (-pair[1], pair[0]))


def certified(base, order, arm, active):
    assert arm["rechecked"] == active
    assert arm["initial"] == order[0]
    assert arm["ns"] > 0
    n = len(base)
    k = arm["visited"]
    vals = arm["values"]
    cap = math.log(9)
    assert len(vals) == k and 0 <= k <= n and arm["padded"] == 32 * math.ceil(k / 32)
    if active:
        assert k and (k == n or k % 32 == 0)
        scores = np.asarray(vals, dtype=np.float64)
        assert np.isfinite(scores).all()
        test = base[order[:k]]
        assert np.all(scores >= test - cap) and np.all(scores <= test + cap)
        win, value = maximum(base, order[:k], vals)
        here = k
        while here > 32:
            step = ((here - 1) // 32) * 32
            assert float(base[order[step]]) + cap >= max(vals[:step])
            here = step
        other = arm["remaining_upper"]
        if k < n:
            assert other == float(base[order[k]]) + cap and other < value
        else:
            assert other is None
    else:
        assert k == 0 and arm["remaining_upper"] is None
        win = order[0]
        value = base[win]
    assert arm["choice"] == win and arm["score"] == value
    assert arm["change"] == value - float(base[win])
    full = arm["dense"]
    if full is not None:
        d = full["values"]
        assert full["ns"] > 0 and full["identical"] and full["max_error"] == 0.0
        assert full["visited"] == len(d) == (n if active else 0)
        assert full["padded"] == 32 * math.ceil(len(d) / 32) and d[:k] == vals
        assert full["choice"] == win and full["score"] == value
        if active:
            decoded = np.asarray(d, np.float64)
            assert np.all(decoded >= base[order] - cap) and np.all(
                decoded <= base[order] + cap
            )
            unsorted = np.empty_like(decoded)
            unsorted[order] = decoded
            assert unsorted.argmax() == win and unsorted[win] == value


def pixel_check(arm, src, ids, boxes):
    j = arm["choice"]
    assert int(ids[j]) == arm["site"] and boxes[j].tolist() == arm["box"]
    left, up, right, end = arm["box"]
    assert 0 <= left < right <= src.width and 0 <= up < end <= src.height
    prefix = struct.pack("<II", right - left, end - up)
    rgb, rgba = sha256(prefix), sha256(prefix)
    for t in range(up, end, 163):
        strip = src.crop((left, t, right, min(end, t + 163)))
        rgb.update(strip.convert("RGB").tobytes())
        rgba.update(strip.convert("RGBA").tobytes())
    assert (arm["rgb"], arm["glyph"]) == (rgb.hexdigest(), rgba.hexdigest())


def verify(row, r, image, d):
    frame.aligned(row, r)
    assert all(
        row[k] == r[k] for k in ("arrays", "answer", "foreign", "donor", "sites")
    )
    assert row["present"] == r["cue"]["answer"]["present"]
    assert row["foreign_present"] == r["cue"]["foreign_y"]["present"]
    first = (d["blank"].astype(np.float64) + d["answer"]) + 1.35 * d["location"]
    assert len(first) == row["sites"] and set(row["arms"]) == set(emit.ARMS)
    order = np.argsort(-first, kind="stable")
    for k, z in row["arms"].items():
        y = row["foreign_present"] if k == "exchanged" else row["present"]
        assert (z["dense"] is not None) == (row["check"] and k != "initial")
        certified(first, order, z, k != "initial" and y)
        pixel_check(z, image, d["ids"], d["boxes"])
    start = row["arms"]["initial"]
    assert all(start[k] == v for k, v in r["arms"]["combined"].items())


def inputs(pin):
    doc, b = s.read("emit", pin)
    assert doc["test_references"] is False and doc["arms"] == list(emit.ARMS)
    _, more = fit.loaded(doc["fit"])
    src, dense, q = emit.previous.closed(doc["field"])
    assert more.items() <= b.items() and q.items() <= b.items()
    assert doc["writer"] == dense["writer"]
    assert len(src) == doc["counts"]["n"] == 4525
    return src, dense, doc, b


def main(pin):
    t = s.begin("seal")
    rows, dense, doc, b = inputs(pin)
    tests = emit.panel(rows)
    counts = Counter()
    ledger = c.consume(emit.PATH, doc["private"])
    for item, row in zip(emit.pages(rows, dense), ledger, strict=True):
        i, r, pic, d = item
        assert i == counts["requests"] and row["check"] == (i in tests)
        verify(row, r, pic, d)
        counts["requests"] += 1
        counts["arms"] += len(row["arms"])
        counts["sites"] += row["sites"]
        counts["dense"] += int(row["check"]) * 4
        if (i + 1) % 500 == 0:
            print("authenticated", i + 1, flush=True)
    assert counts["requests"] == 4525 and counts["dense"] == 128
    assert counts["sites"] == doc["counts"]["sites"]
    s.publish(
        "seal",
        t,
        b | s.bind(s.R / "seal.py"),
        emit=pin,
        field=doc["field"],
        fit=doc["fit"],
        private=doc["private"],
        verified=counts,
        dense_mismatches=0,
        test_references=False,
    )


def closed(pin):
    doc, b = s.read("seal", pin)
    rows, dense, release, more = inputs(doc["emit"])
    assert (
        more.items() <= b.items() and doc["verified"]["requests"] == len(rows) == 4525
    )
    assert all(doc[k] == release[k] for k in ("field", "fit", "private"))
    assert doc["test_references"] is False and doc["dense_mismatches"] == 0
    values = list(c.consume(emit.PATH, doc["private"]))
    for r, a in zip(rows, values, strict=True):
        frame.aligned(r, a)
    return rows, dense, values, doc, b


if __name__ == "__main__":
    main(*sys.argv[1:])
