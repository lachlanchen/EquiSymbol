"""Development-only choices and one-to-one localization criteria."""

from __future__ import annotations
import itertools
import time

import cv2
import numpy as np
from radial.stream_locator import Spot, suppress
from radial.stream_capture import clipped
from radial.stream_rubbing_camera import plane, LEVELS, candidates, merge
from research.stream_localization import overlap, pairing
from research.stream_rubbings import PUBLIC, examples, source, sha, write, cpu, receipt

PIN = "1ae2feae1b4348acbfe22d87cde3ec0d8223e32803a6a929efd68dd5ad12208b"
BENCH = PUBLIC / "contrast.json"
CUTS = tuple(i / 40 for i in range(2, 27))
CLASSIC = tuple(itertools.product((25, 50, 80), (1, 2, 3, 5, 8)))
SCALES = ((512,), (768,), LEVELS)


def classical(image, choices=CLASSIC):
    gray, (left, top, a, b, w, h) = plane(image, 512)
    blurred = cv2.GaussianBlur(gray, (0, 0), 5.0)
    diff = cv2.subtract(gray, blurred)
    output = {}
    for threshold, radius in choices:
        on = (diff >= threshold).astype("uint8")
        k = 2 * radius + 1
        rect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        join = cv2.dilate(on, rect)
        _, _, statistics, _ = cv2.connectedComponentsWithStats(join)
        proposals = []
        for x, y, dx, dy, area in statistics[1:]:
            # Reverse dilation at the outside extremities, leaving two pixels of context.
            x = int(x) + radius - 2 - left
            y = int(y) + radius - 2 - top
            dx = int(dx) - 2 * radius + 4
            dy = int(dy) - 2 * radius + 4
            if not (
                7 <= min(dx, dy)
                and 12 <= max(dx, dy) <= 160
                and 0 <= x + dx / 2 < a
                and 0 <= y + dy / 2 < b
            ):
                continue
            box = clipped((x * w / a, y * h / b, (x + dx) * w / a, (y + dy) * h / b), w, h)
            if min(box[2] - box[0], box[3] - box[1]) >= 3:
                proposals.append(
                    Spot(box, min(1.0, float(area) / (dx + 2 * radius) / (dy + 2 * radius)))
                )
        ix = suppress([s.box for s in proposals], [s.score for s in proposals])
        output[(threshold, radius)] = [proposals[i] for i in ix]
    return output


def boxes(t):
    return [s["box"] for s in t["sites"]]


def counts(truth, predicted, cuts=(0.0,)):
    iou = overlap(truth, [s.box for s in predicted])
    scores = np.array([s.score for s in predicted])
    cache = {}
    for cut in cuts:
        use = scores >= cut
        active = int(use.sum())
        if active not in cache:
            cache[active] = (len(truth), active, len(pairing(iou[:, use], 0.5)[0]))
        yield cache[active]


def table(total):
    n, p, t = map(int, total)
    return dict(
        references=n,
        proposals=p,
        matched=t,
        precision=t / max(p, 1),
        recall=t / max(n, 1),
        f1=2 * t / max(p + n, 1),
    )


def options(variants):
    m = max(x["f1"] for x in variants)
    return min(
        (x for x in variants if x["f1"] >= m - 0.003),
        key=lambda a: (sum(s * s for s in a["levels"]), -a["f1"], -a["cut"]),
    )


def choose(net, info, batch=6):
    totals = {levels: np.zeros((len(CUTS), 3), dtype="int64") for levels in SCALES}
    iterator = examples(info, "dev")
    while rows := list(itertools.islice(iterator, batch)):
        images = [im for r, im, t in rows]
        proposals = [candidates(net, images, k) for k in LEVELS]
        for (_, _, truth), lo, hi in zip(rows, *proposals, strict=True):
            for levels, spots in zip(SCALES, (merge(lo), merge(hi), merge(lo, hi)), strict=True):
                totals[levels] += np.asarray(list(counts(boxes(truth), spots, CUTS)))
    variants = [
        dict(cut=c, levels=levels, **table(a))
        for levels, data in totals.items()
        for c, a in zip(CUTS, data, strict=True)
    ]
    return dict(variants=variants, choice=options(variants))


def main():
    start = time.perf_counter()
    cg = cpu()
    if BENCH.exists():
        raise FileExistsError(BENCH)
    info = source(PIN)
    totals = {key: np.zeros(3, dtype="int64") for key in CLASSIC}
    for i, (r, image, targets) in enumerate(examples(info, "dev")):
        for key, spots in classical(image).items():
            totals[key] += next(counts(boxes(targets), spots))
        if i % 100 == 99:
            print(i + 1, round(time.perf_counter() - start, 2), flush=True)
    variants = [dict(settings=k, **table(x)) for k, x in totals.items()]
    assert all(x["references"] == info["parts"]["dev"]["sites"] for x in variants)
    best = max(variants, key=lambda x: x["f1"])
    write(
        BENCH,
        dict(source=PIN, code=sha(__file__), variants=variants, choice=best, cost=receipt(cg, start)),
    )
    print(sha(BENCH), best)


if __name__ == "__main__":
    main()
