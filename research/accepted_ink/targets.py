"""Original training polygons as simultaneous answers on a fixed grid."""

from collections import Counter
from contextlib import ExitStack
import os
import sys

import numpy as np
import shapely as sh

from equisymbol.visual_dialogue import accepted_ink as net
from research.bilingual_evidence import metrics, recount as exact, source
from research.conditional_ink import material
from . import observe, study as s
from .study import c

X = s.W / "input.f16"
Y = s.W / "hits.u8"


def accepted(boxes, actual):
    truth = np.asarray(list(map(int, actual)), np.int64).reshape(4, 2)
    poly = sh.convex_hull(sh.multipoints(truth))
    u, v = truth.min(0)
    z, w = truth.max(0)
    left, t, r, b = boxes.astype(np.int64).T
    overlap = np.maximum(0, np.minimum(r, z) - np.maximum(left, u)) * np.maximum(
        0, np.minimum(b, w) - np.maximum(t, v)
    )
    area = (r - left) * (b - t)
    size = sh.area(poly)
    keep = np.flatnonzero(
        (2 * overlap >= area)
        & (2 * overlap >= size)
        & (2 * size >= area)
        & (2 * area >= size)
    )
    hits = np.zeros(len(boxes), bool)
    if not len(keep):
        return hits, keep
    test = boxes[keep]
    crop = sh.box(*test.T)
    common = sh.area(sh.intersection(crop, poly))
    corners = test[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    whole = np.concatenate((corners, np.broadcast_to(truth, corners.shape)), axis=1)
    outside = sh.area(sh.convex_hull(sh.multipoints(whole)))
    if (outside <= 0).any() or not (
        np.isfinite(common).all() and np.isfinite(outside).all()
    ):
        raise ArithmeticError("Invalid polygon")
    hits[keep] = common / outside >= 0.5
    # Use the original calculation at numerical boundaries.
    for i in keep[np.abs(common / outside - 0.5) < 1e-10]:
        hits[i] = metrics.overlap(boxes[i], actual)[0] >= 0.5
    return hits, keep


def example(r, d, paper, audit=False):
    boxes = d["box"]
    ids = np.flatnonzero(boxes[:, 0] >= 0)
    eligible = boxes[ids]
    x = net.features(
        r["size"], paper, ids, eligible, d["base"][ids], d["question"][ids]
    )
    y = np.zeros(net.SITES, np.uint8)
    truth = r["rectangle"]
    hits, possible = accepted(eligible, truth)
    y[ids] = hits
    if audit:
        for i in np.union1d(possible, np.arange(0, len(ids), 47)):
            rect = tuple(map(int, eligible[i]))
            ratio, _ = exact.physical(truth, rect)
            expected = metrics.overlap(rect, truth)[0] >= 0.5
            assert bool(hits[i]) == expected and (
                ratio * 2 == 1 or (ratio * 2 > 1) == expected
            )
    assert np.array_equal(x[..., 0].reshape(-1).nonzero()[0], ids)
    return x, y, len(possible), len(ids)


def main(pin):
    start = s.begin("targets")
    doc, b = s.read("observe", pin)
    rows, header, more = source.rows(doc["projection"], "train")
    assert not doc["test_references"] and len(rows) == doc["questions"] == observe.COUNT
    c.check(observe.RAW, doc["observations"])
    materials = c.read(material.s.path("material"), doc["data"])
    path = c.check(material.DATA / "paper", materials["files"]["paper"])
    raw = np.memmap(
        observe.RAW, dtype=observe.FORMAT, mode="r", shape=(len(rows), net.SITES)
    )
    paper = np.memmap(path, dtype="<f4", mode="r", shape=(len(rows), 4))
    stats = Counter()
    multiplicity = Counter()
    with ExitStack() as scope:
        xout = scope.enter_context(X.open("xb"))
        yout = scope.enter_context(Y.open("xb"))
        for i, r in enumerate(rows):
            x, y, count, eligible = example(r, raw[i], paper[i], i < 128)
            k = int(y.sum())
            xout.write(x.tobytes())
            yout.write(y.tobytes())
            multiplicity[k] += 1
            stats.update(
                questions=1,
                sites=eligible,
                examined=count,
                accept=k,
                empty=int(not k),
                several=int(k > 1),
            )
            if (i + 1) % 1000 == 0:
                print(i + 1, stats["accept"], flush=True)
        for fd in (xout, yout):
            fd.flush()
            os.fsync(fd.fileno())
    assert stats["sites"] == doc["sites"] and not header["test_references"]
    assert (
        X.stat().st_size
        == Y.stat().st_size * net.CHANNELS * 2
        == len(rows) * net.SITES * net.CHANNELS * 2
    )
    h = (
        b
        | more
        | s.bind(
            s.R / "targets.py",
            "research/bilingual_evidence/metrics.py",
            "research/bilingual_evidence/recount.py",
        )
    )
    s.publish(
        "targets",
        start,
        h,
        observed=pin,
        inputs=c.sha(X),
        labels=c.sha(Y),
        counts=dict(stats),
        audit_first=128,
        shapely=sh.__version__,
        geos=sh.geos_version_string,
        multiplicity={str(k): v for k, v in sorted(multiplicity.items())},
        test_references=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
