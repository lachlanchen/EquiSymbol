"""Calibrate once on development print and freeze unlabeled page outputs."""

from __future__ import annotations
from dataclasses import asdict
from fractions import Fraction
from itertools import groupby
import math
import os
import sys
import time
import numpy as np
from PIL import Image
from radial.stream_inline import iou
from radial.stream_print import Verified
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_mixed_material import language
from research.stream_inline_material import source_data, digest
from research.emit_stream_inline import SOURCE, cpu, receipt
from research.emit_stream_print import (
    restore,
    CN,
    record,
    sources as old_pages,
    SEAL as EARLIER,
    LOCAL as PREVIOUS,
)
from research.train_stream_contrast import (
    PUBLIC,
    LOCAL,
    TRIAL,
    STEPS,
    CHECK,
    IMAGES,
    FIT,
    OLD,
    PLAN,
    DEV,
    Corpus,
    signatures,
)
from research.stream_contrast_material import inputs, verify as original, MANIFEST, RULES

EARLY = "c35840c0f07675892e6277b3a896a6d65b67adf6676378f10aeaa86e27032710"
SEAL = PUBLIC / "freeze.json"
CONFIG = PUBLIC / "threshold.json"
CALIBRATION = LOCAL / "dev.jsonl.gz"
PARTS = ("new", "fresh", "repeat")
VIEWS = ("flow", "binary", "other", "simulated_en", "simulated_zh")
BRANCH = "contrast"


def signature():
    return {
        f: sha(f)
        for f in [
            "research/emit_stream_contrast.py",
            "research/stream_contrast_material.py",
            "research/stream_mixed_material.py",
            "research/stream_exam_kit.py",
            "radial/stream_exchange.py",
            "tests/test_emit_stream_contrast.py",
        ]
    } | signatures()


def model(fit):
    if not fit or sha(FIT) != fit:
        raise ValueError("wrong verifier weights")
    m = read(FIT)
    if (
        m["inputs"] != signatures()
        or m["plan"] != PLAN
        or m["original"] != OLD
        or m["batches"] != STEPS
        or m["mode"] != "fit"
        or m["files"]["preflight"] != sha(TRIAL)
        or sha(IMAGES) != m["files"]["art"]
        or sha(EARLIER) != EARLY
    ):
        raise ValueError("wrong training conditions")
    old = restore(OLD)
    old.threshold = read(EARLIER)["thresholds"]["check"]
    return old, Verified.load(old.detector, CHECK, expected=m["files"]["weights"], threshold=0.5)


def optimize(rows):
    """Sweep scores with assignment updates. Partial ties never define a threshold."""
    schedule = []
    counts = {s: [0, 0, 0, 0] for s in VIEWS}  # truth, tp, proposed, negative pages marked
    ordinary = {s: 0 for s in VIEWS}
    edges = {}
    view = []
    for j, r in enumerate(rows):
        v = r["view"]
        view.append(v)
        counts[v][0] += len(r["gold"])
        ordinary[v] += int(not r["gold"])
        for k, m in enumerate(r["marks"]):
            edges[j, k] = [(j, q) for q, b in enumerate(r["gold"]) if iou(m["box"], b) >= 0.5]
            schedule.append((m["probability"], (j, k)))
    if any(not a[0] for a in counts.values()) or any(x == 0 for x in ordinary.values()):
        raise ValueError("missing calibration stratum")
    paired = {}

    def augment(idx, seen):
        for k in edges[idx]:
            if k in seen:
                continue
            seen.add(k)
            if k not in paired or augment(paired[k], seen):
                paired[k] = idx
                return True
        return False

    def snapshot(p):
        mean = sum(Fraction(2 * t, n + m) for n, t, m, _ in counts.values()) / len(counts)
        marks = sum(z[3] for z in counts.values())
        return (mean, -marks, p), dict(
            threshold=p,
            mean=float(mean),
            alarm_pages=marks,
            counts={
                k: dict(truth=n, tp=t, pred=m, marked_negative=b, negative=ordinary[k])
                for k, (n, t, m, b) in counts.items()
            },
        )

    used = set()
    best = snapshot(math.nextafter(1, 2))
    for prob, tied in groupby(sorted(schedule, reverse=True), lambda z: z[0]):
        # False positives alone can only make a threshold worse.
        changed = False
        for _, idx in tied:
            j = idx[0]
            cell = counts[view[j]]
            cell[2] += 1
            if not rows[j]["gold"] and j not in used:
                used.add(j)
                cell[3] += 1
            if augment(idx, set()):
                cell[1] += 1
                changed = True
        if any(10 * counts[v][3] > ordinary[v] for v in VIEWS[-2:]):
            break
        if changed:
            trial = snapshot(prob)
            if trial[0] > best[0]:
                best = trial
    return best[1]


def pages(part):
    data = source_data(SOURCE)
    path = CN / (part + ".json")
    if sha(path) != data["files"][path.name]:
        raise ValueError("bad development references")
    # The original file interleaves dev/test. Select dev identifiers before
    # asking for any pixels, and forward only the development gold boxes.
    return {
        r["id"]: {k: r[k] for k in ("id", "source", "view", "gold")}
        for r in read(path)
        if r["split"] == "dev" and r["view"] in VIEWS[:3]
    }


def calibration(net):
    g = Corpus("dev")
    for is_latin in (True, False):
        for i in range(64):
            a, b = g.draw(is_latin, i % 2 == 0, large=True)
            yield dict(
                id=i,
                source=digest(a.tobytes()),
                gold=[b] if b else [],
                view="simulated_en" if is_latin else "simulated_zh",
                marks=list(map(asdict, net.both(Image.fromarray(a))[1])),
            )
    for part in ("calibration", "evaluation"):
        keep = pages(part)
        if len(keep) != (30 if part == "calibration" else 60):
            raise ValueError("dev membership")
        for r in keep.values():
            data = (CN / "pictures" / (r["source"] + ".png")).read_bytes()
            if digest(data) != r["source"]:
                raise ValueError("bad source")
            from io import BytesIO

            with Image.open(BytesIO(data)) as im:
                yield dict(**r, marks=list(map(asdict, net.both(im)[1])))


def source(cohort, pin):
    if cohort == "new":
        return inputs(pin)
    return old_pages(cohort)


def archive(name):
    if name not in PARTS:
        raise ValueError("unknown cohort")
    return LOCAL / (name + ".jsonl.gz")


def emit(page, old, trained, previous, joint, thr):
    t = time.perf_counter()
    base, p = trained.both(page)
    first = time.perf_counter() - t
    new = record(page, tuple(v for v in p if v.probability >= thr), joint)
    included = time.perf_counter() - t
    if previous is None:
        # The first detector ran at native methods and its original scale.
        centre = old.detector.candidates(page, floor=old.detector.threshold)
        from radial.stream_print import grayscale

        check = old.score(grayscale(page), base)
        prior = dict(
            baseline=record(page, centre, joint),
            check=record(page, tuple(v for v in check if v.probability >= old.threshold), joint),
        )
    else:
        prior = previous["arms"]
    return dict(arms=dict(**prior, contrast=new), elapsed=[first, included, time.perf_counter() - t])


def main(fit, book):
    start = time.perf_counter()
    cg = cpu()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    app = QApplication([])
    assert app and not SEAL.exists() and not CONFIG.exists()
    if sha(MANIFEST) != book:
        raise ValueError("bind new works first")
    original(book)
    pins = signature()
    _, wire = language()
    old, net = model(fit)
    data = list(calibration(net))
    threshold = optimize(data)
    write(
        CONFIG,
        dict(
            fit=fit,
            dev=save_rows(CALIBRATION, data),
            seed=DEV,
            default=threshold,
            rows=len(data),
            study=PLAN,
        ),
    )
    print("threshold", sha(CONFIG), threshold, flush=True)
    del data
    files = {}
    timing = {}
    for part in PARTS:
        batch = []
        older = (
            None
            if part == "new"
            else load_rows(PREVIOUS / archive(part).name, read(EARLIER)["files"][archive(part).name])
        )
        for i, (addr, pic) in enumerate(source(part, book)):
            prev = next(older) if older is not None else None
            if prev is not None:
                assert prev["id"] == addr["id"] and prev["source"] == addr["source"]
            batch.append(dict(**addr, **emit(pic, old, net, prev, wire, threshold["threshold"])))
            if (i + 1) % 60 == 0:
                print(part, i + 1, round(time.perf_counter() - start, 1), flush=True)
        if older is not None:
            assert next(older, None) is None
        a = np.array([x["elapsed"] for x in batch])
        files[part] = save_rows(archive(part), batch)
        timing[part] = dict(
            n=len(batch), median=np.median(a, axis=0).tolist(), seconds=a.sum(0).tolist()
        )
    if pins != signature():
        raise ValueError("code changed")
    write(
        SEAL,
        dict(
            fit=fit,
            book=book,
            study=PLAN,
            selection=sha(CONFIG),
            rules=RULES,
            thresholds=dict(**read(EARLIER)["thresholds"], contrast=threshold["threshold"]),
            early=EARLY,
            files=files,
            bindings=pins,
            timing=timing,
            cost=receipt(cg, start),
        ),
    )
    print("closed", sha(SEAL), timing)


if __name__ == "__main__":
    main(*sys.argv[1:])
