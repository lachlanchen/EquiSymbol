"""Verify type vs glyph without exposing target boxes or page identity at inference."""

from __future__ import annotations
import sys
from dataclasses import asdict
import time
import numpy as np

from radial.stream_print import Verified
from radial.stream_inline import in_order, extract
from radial.stream_exchange import dumps, loads
from research.train_stream_print import (
    LOCAL,
    PUBLIC,
    FILE,
    WEIGHTS,
    TRIAL,
    first,
    signatures,
    UPDATES,
    REGISTERED,
)
from research.emit_stream_inline import SOURCE, cpu, receipt, optimize
from research.stream_inline_material import source_data, inputs as chinese, LOCAL as CN, digest
from research.stream_print_material import inputs as pg, INFO
from research.stream_mixed_material import language
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows

BOOKS = "38efcd70b447a3ac53fc7455f053f31176cddcd3ec242f3be42d9a165f9e7637"
BASELINE = "a913366fab2203aeb107d0a479b23f1cea492b97a6c62560a68484652470dad1"
SEAL = PUBLIC / "freeze.json"
SELECT = PUBLIC / "selection.json"
ARMS = ("baseline", "check")
COHORTS = ("fresh", "repeat")


def bind():
    paths = [
        "research/emit_stream_print.py",
        "research/emit_stream_inline.py",
        "research/stream_print_material.py",
        "research/stream_inline_material.py",
        "research/train_stream_print.py",
        "research/stream_mixed_material.py",
        "research/stream_exam_kit.py",
        *["radial/stream_" + k + ".py" for k in ["print", "inline", "tape", "folio", "exchange"]],
    ]
    return {p: sha(p) for p in paths}


def restore(pin):
    if (
        not pin
        or sha(FILE) != pin
        or sha(INFO) != BOOKS
        or sha(PUBLIC.parent / "freeze.json") != BASELINE
    ):
        raise ValueError("wrong original producers")
    info = read(FILE)
    if (
        info["steps"] != UPDATES
        or info["action"] != "fit"
        or info["file"]["trial"] != sha(TRIAL)
        or info["inputs"] != signatures()
        or info["plan"] != REGISTERED
        or info["file"]["insertions"] != sha(LOCAL / "inserts.json")
    ):
        raise ValueError("wrong fit")
    return Verified.load(first(), WEIGHTS, expected=info["file"]["weights"], threshold=0.5)


def ordered(rows):
    return [a for line in in_order(rows) for a in line]


def calibrate(detector):
    file = CN / "calibration.json"
    if sha(file) != source_data(SOURCE)["files"][file.name]:
        raise ValueError("calibration keys")
    items = []
    truth = []
    stored = []
    for (addr, page), r in zip(chinese(SOURCE, "calibration"), read(file), strict=True):
        assert (
            r["source"] == addr["source"]
            and r["id"] == addr["id"]
            and r["view"] == "flow"
            and r["split"] == "dev"
        )
        a, q = detector.both(page)
        stored.append(dict(**addr, arms={"check": list(map(asdict, q)), "centre": list(map(asdict, a))}))
        items.append(q)
        truth.append(r["gold"])
    assert len(items) == 30
    return stored, optimize(truth, items, False)


def record(page, marks, joint):
    selected = ordered(marks)
    original = extract(page, selected)
    if not selected:
        return dict(marks=[], tape=None, pixels=original.fingerprint, steps=0)
    wire = dumps(joint.encode(original))
    reply = joint.read(loads(wire, joint))
    saved = []
    for m, g in zip(selected, reply.cells.cells, strict=True):
        if g.rgba != page.crop(m.box).convert("RGBA").tobytes():
            raise ValueError("lost source crop")
        saved.append(dict(**asdict(m), rgba=g.digest))
    assert reply.cells.fingerprint == original.fingerprint
    return dict(marks=saved, tape=digest(wire), pixels=original.fingerprint, steps=len(reply.addresses))


def sources(cohort):
    if cohort == "fresh":
        return pg(BOOKS)
    if cohort == "repeat":
        return chinese(SOURCE, "evaluation")
    raise KeyError(cohort)


def evaluate(detector, joint, page):
    t = time.perf_counter()
    a = detector.detector.candidates(page, floor=detector.detector.threshold)
    s = time.perf_counter()
    b = detector.candidates(page)
    finish = time.perf_counter()
    rows = {k: record(page, results, joint) for k, results in zip(ARMS, (a, b), strict=True)}
    return dict(arms=rows, timing=[s - t, finish - s, time.perf_counter() - finish])


def main(pin):
    if SELECT.exists() or SEAL.exists():
        raise FileExistsError("release exists")
    start = time.perf_counter()
    cg = cpu()
    binding = bind()
    detector = restore(pin)
    _, wire = language()
    cal, s = calibrate(detector)
    files = {"dev.jsonl.gz": save_rows(LOCAL / "dev.jsonl.gz", cal)}
    detector.threshold = s["threshold"]
    write(
        SELECT,
        dict(
            protocol=REGISTERED,
            fit=pin,
            threshold=s,
            sources=SOURCE,
            comparison=BOOKS,
            dev=files["dev.jsonl.gz"],
        ),
    )
    print("calibration", sha(SELECT), s, flush=True)
    details = {}
    thresholds = dict(check=detector.threshold, baseline=detector.detector.threshold)
    assert (
        thresholds["baseline"]
        == read(PUBLIC.parent / "freeze.json")["selected"]["paragraph"]["threshold"]
    )
    for name in COHORTS:
        rows = []
        for rec, page in sources(name):
            rows.append(dict(**rec, **evaluate(detector, wire, page)))
            if len(rows) % 50 == 0:
                print(name, len(rows), round(time.perf_counter() - start, 2), flush=True)
        if len(rows) != (
            read(INFO)["counts"]["pages"]
            if name == "fresh"
            else source_data(SOURCE)["counts"]["evaluation"]
        ):
            raise ValueError("incomplete panel")
        times = np.asarray([r["timing"] for r in rows])
        details[name] = dict(
            count=len(rows), median=np.median(times, 0).tolist(), total=times.sum(0).tolist()
        )
        k = name + ".jsonl.gz"
        files[k] = save_rows(LOCAL / k, rows)
    assert binding == bind() and sha(FILE) == pin
    write(
        SEAL,
        dict(
            fit=pin,
            study=REGISTERED,
            old=BASELINE,
            comparison=BOOKS,
            selection=sha(SELECT),
            thresholds=thresholds,
            files=files,
            details=details,
            resources=receipt(cg, start),
            bindings=binding,
        ),
    )
    print("frozen", sha(SEAL), details, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
