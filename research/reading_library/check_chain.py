"""Compare the photographed TRAIN observations with dense ordered products."""

import sys
import numpy as np

from equisymbol.document_eye import index as ix, observe
from research.document_eye import streams, atlas
from . import study as b
from .study import c, z


def decoded(marks):
    directions = marks[:, :5].astype(int)
    p = marks[:, 5:10].astype(float)
    raw = p / p.sum(1)[:, None]
    a = np.sort(directions, axis=1)
    assert not np.any((a[:, 1:] == a[:, :-1]) & (a[:, 1:] >= 0))
    assert np.all(directions >= -1) and np.all(directions < ix.WIDTH)
    rounded = np.floor(raw * 255)
    residual = 255 - rounded.sum(1)
    pick = np.argsort(rounded - raw * 255, axis=1, kind="stable")
    ii, jj = np.where(np.arange(5) < residual[:, None])
    rounded[ii, pick[ii, jj]] += 1
    actual, counts = ix.symbols(marks)
    assert (directions == actual).all() and (rounded == counts).all()
    assert np.all(np.abs(raw - rounded / 255) <= 1 / 255 + 1e-15)
    return directions, rounded / 255, raw


def predecessor(values, k):
    out = np.zeros_like(values)
    out[k:] = values[:-k]
    return out


def path(x, y, z):
    """Explicitly enumerate all four three-mark placements."""
    y1 = predecessor(y, 1)
    y2 = predecessor(y, 2)
    z2, z3, z4 = [predecessor(z, d) for d in (2, 3, 4)]
    return np.column_stack(
        (
            x,
            x * (4 * y1 + y2) / 5,
            x * (16 * y1 * z2 + 4 * (y1 + y2) * z3 + y2 * z4) / 25,
        )
    )


def dense(cache, q, k):
    ids, ticks, native = cache
    d, r, p = q
    label = d[k]
    rounded = np.zeros(len(ids))
    original = np.zeros(len(ids))
    for j in range(5):
        if label[j] >= 0:
            mask = ids == label[j]
            rounded += np.sum(ticks * mask, axis=1) * r[k, j]
            original += np.sum(native * mask, axis=1) * p[k, j]
    return rounded, original


def inspect(observations, questions):
    idx = ix.Index.build(observations)
    docs = [decoded(o) for o in observations]
    ends = idx.end.astype(int)
    assert np.all(
        np.diff(ends, prepend=0) - 2 == np.array([len(x) for x in observations])
    )
    checked = events = 0
    drift = 0.0
    peaks = np.zeros(3)
    nonzero = np.zeros(3, dtype=np.int64)
    for question in questions:
        prompts = decoded(question)
        address = np.empty(0, np.int32)
        state = np.empty((0, 3), float)
        history = []
        for j in range(len(question)):
            ids, weights = ix.symbols(question[j : j + 1])
            loc, hit, cost = idx.hits(ids[0], weights[0])
            row = ix.channels(loc, hit, address, state)
            address, state = loc, row[:, [0, 2, 3]]
            sparse = np.zeros((ends[-1], 3))
            sparse[address] = row[:, 2:]
            now = []
            for k, cache in enumerate(docs):
                p, o = dense(cache, prompts, j)
                now.append((p, o))
                if not len(p):
                    continue
                zero = np.zeros(len(p))
                stack = [[p, o]] + [old[k] for old in history[-2:][::-1]]
                stack.extend([[zero, zero]] * (3 - len(stack)))
                reference, direct = [path(*v) for v in zip(*stack, strict=True)]
                current = sparse[ends[k] - len(p) : ends[k]]
                delta = np.abs(current - reference)
                assert delta.max() < 1e-13
                drift = max(drift, float(delta.max()))
                peaks = np.maximum(peaks, np.max(np.abs(reference - direct), axis=0))
                nonzero += np.sum(reference > 0, axis=0)
                checked += len(p)
            events += cost
            history.append(now)
    assert np.all(peaks <= np.arange(2, 7, 2) / 255 + 1e-14)
    return dict(
        pages=len(docs),
        questions=len(questions),
        postings=events,
        pairs=checked,
        values=3 * checked,
        nonzero=nonzero.tolist(),
        max_rounding_change=peaks.tolist(),
        sparse_vs_expansion=drift,
    )


def main(pin):
    tick, bound = b.start(
        "chain",
        b.A / "kernel.json",
        b.R / "check_chain.py",
        b.S / "observe.py",
        "research/formal/ReadingLibrary.lean",
        z.R / "atlas.py",
        z.R / "streams.py",
        z.path("streams"),
    )
    rec = z.read("streams", pin)
    src = z.read("patches", rec["original"])
    rows = list(z.lines(rec, streams.PAGES))[:16]
    codes = atlas.as_map(src, atlas.QUESTIONS, "<i4", (-1,))
    ink = atlas.as_map(rec, streams.SENSE, "<f4", (-1, observe.CHANNELS))
    docs = []
    questions = []
    for u in rows:
        x = ink[u["visual"] : u["visual"] + u["seen"]]
        assert c.digest(x.tobytes()) == u["stream"]
        docs.append(x)
        questions.append(observe.sharp(codes[u["ask"] : u["ask"] + u["q"]]))
    # Also use a real sensed prefix as query to exercise two uncertain sides.
    noisy = [x[:16] for x in docs if len(x)]
    result = dict(printed=inspect(docs, questions), noisy=inspect(docs, noisy))
    b.publish(
        "chain",
        tick,
        bound,
        streams=pin,
        selection="first 16 TRAIN in stored order",
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
