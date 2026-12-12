"""Choose how much detail to read from the original development set and a denser view."""

from __future__ import annotations
from collections import Counter
from itertools import combinations
import sys
import time
from PIL import Image
import numpy as np
import torch
import cv2

from radial.stream_rubbing_camera import RubbingCamera, plane, merge
from radial.stream_plate_scale import Detail, candidates, needs_detail, backed, stage, SCALES
from research.stream_rubbing_baselines import PIN, table, boxes
from research.stream_rubbings import source, examples, ROOT, PUBLIC, sha, write, verify
from research.stream_localization import overlap, pairing
from research.stream_runtime import job
from research.train_stream_rubbing_camera import BUNDLE, FIT

OUT = PUBLIC / "scale"
TEMP = ROOT / "scale"
PLAN = "2d399bceef21712f2423fbe6ed0b752de15db57d37f129b8bf93151ba7e54cad"
PINNED = "9007beb29b5c3336aef73722e88271beb5a019026c0e1591aad15b4f561309cc"
CHOICE = OUT / "selection.json"
SIZES = [k for n in range(1, 4) for k in combinations(SCALES, n)]
CUTS = tuple(i / 40 for i in range(6, 23))


def code():
    return {
        p: sha(p)
        for p in (
            "radial/stream_rubbing_camera.py",
            "radial/stream_plate_scale.py",
            "radial/stream_locator.py",
            "research/choose_stream_plate_scale.py",
            "research/stream_rubbing_baselines.py",
            "research/stream_rubbings.py",
        )
    }


def setup(device):
    meta = verify(FIT, PINNED)
    if (
        sha(OUT / "plan.md") != PLAN
        or meta["camera"] != "44fe600cf1b5246029b917013be48238295ecef603bc928faadc76e5ec28894f"
    ):
        raise ValueError("changed training")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = True
    return RubbingCamera.load(BUNDLE, expected=meta["camera"], device=device)


def views(info):
    canvas = None
    for i, (_, im, truth) in enumerate(examples(info, "dev")):
        bb = boxes(truth)
        yield "original", im, bb
        if i % 16 == 0:
            canvas = Image.new("L", (2048, 2048), 255)
            targets = []
        xx, yy = (i % 4) * 512, ((i % 16) // 4) * 512
        array, (x, y, w, h, s, t) = plane(im, 512)
        canvas.paste(Image.fromarray(array), (xx, yy))
        for a, b, c, d in bb:
            targets.append(
                (xx + x + a * w / s, yy + y + b * h / t, xx + x + c * w / s, yy + y + d * h / t)
            )
        if i % 16 == 15:
            yield "dense", canvas, targets


def ranks(truth, proposals, confidence, cuts):
    matrix = overlap(truth, [p.box for p in proposals])
    key = {}
    for threshold in cuts:
        yes = confidence >= threshold
        n = int(yes.sum())
        if n not in key:
            key[n] = np.asarray([len(truth), n, len(pairing(matrix[:, yes])[0])])
        yield key[n]


def policies():
    yield (), 0.275, False
    for ss in SIZES:
        for toggle in (False, True):
            for cutoff in CUTS:
                yield ss, cutoff, toggle


def evaluate(base, info):
    cfg = list(policies())
    totals = {k: np.zeros((len(cfg), 3), np.int64) for k in ("original", "dense")}
    area = Counter()
    counts = Counter()
    used = Counter()
    start = time.perf_counter()
    for k, img, truth in views(info):
        low = base.locate([img])[0]
        first = next(ranks(truth, low, np.ones(len(low)), [0.0]))
        if needs_detail(img.size, low):
            used[k] += 1
            raw = {}
            for scale in SCALES:
                raw[scale] = candidates(base.net, img, scale)
                area[scale] += int(np.prod(stage(img, scale)[0].size))
            values = [first]
            for ss in SIZES:
                pool = merge(*(raw[t] for t in ss))
                for v in (np.asarray([p.score for p in pool]), backed(pool)):
                    values.extend(ranks(truth, pool, v, CUTS))
            totals[k] += np.stack(values)
        else:
            totals[k] += first
        counts[k] += 1
        if sum(counts.values()) % 50 == 0:
            print(counts, used, round(time.perf_counter() - start, 2), flush=True)
    assert counts == dict(original=442, dense=27)
    rows = []
    for i, (ss, cut, paired) in enumerate(cfg):
        a, b = (table(totals[key][i]) for key in ("original", "dense"))
        rows.append(
            dict(
                scales=list(ss),
                threshold=cut,
                paired=paired,
                pixels=sum(area[s] for s in ss),
                score=0.5 * (a["f1"] + b["f1"]),
                original=a,
                dense=b,
            )
        )
    return rows, counts, used


def select(rows):
    floor = rows[0]["original"]["f1"] - 0.01
    eligible = [r for r in rows if r["original"]["f1"] >= floor]
    limit = max(r["score"] for r in eligible) - 0.003
    return min(
        (r for r in eligible if r["score"] >= limit),
        key=lambda r: (r["pixels"], -r["threshold"], r["paired"], r["scales"]),
    )


def config(pin):
    info = verify(CHOICE, pin)
    if info["plan"] != PLAN or info["implementation"] != code() or info["fit"] != PINNED:
        raise ValueError("changed calibration")
    choice = select(info["variants"])
    if choice != info["choice"]:
        raise ValueError("selection changed")
    return Detail(tuple(choice["scales"]), choice["threshold"], choice["paired"])


def run(pin):
    if pin != PLAN or CHOICE.exists():
        raise ValueError("check protocol")
    start = time.perf_counter()
    info = source(PIN)
    cv2.setNumThreads(1)
    with job(0.40) as run:
        base = setup(run.device)
        rows, counts, used = evaluate(base, info)
        use = run.usage()
    choice = select(rows)
    write(
        CHOICE,
        dict(
            implementation=code(),
            plan=pin,
            data=PIN,
            fit=PINNED,
            views=counts,
            triggered=used,
            variants=rows,
            choice=choice,
            gpu=use,
            seconds=time.perf_counter() - start,
        ),
    )
    print(sha(CHOICE), choice)


if __name__ == "__main__":
    run(*sys.argv[1:])
