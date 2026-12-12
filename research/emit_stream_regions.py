"""Choose the dense boundary cutoff once. Collect original pixels before scoring."""

from __future__ import annotations
import os
import time
import sys
import numpy as np
from radial.stream_regions import Regions
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.stream_mixed_material import language
from research.emit_stream_inline import cpu, receipt
from research.emit_stream_print import record
from research.train_stream_regions import (
    bindings,
    ART,
    NET,
    FIT,
    TRIAL,
    STEPS,
    OLD,
    PLAN,
    PUBLIC,
    LOCAL,
)
from research.stream_regions_material import inputs, verify, RULES, PRIOR
from research.emit_stream_contrast import DEV, calibration, optimize
from research import emit_stream_contrast as earlier

EARLY = "470af44983816d600a659a89a8e8465982007829a02245a861e5d285f643a86f"
BOOK = "f012a3d666f518c4b5bdb93c17648edb81fe969b54cfcc320fb852b0ef8b8b05"
EARLIER = earlier.SEAL
SEAL = PUBLIC / "freeze.json"
CONFIG = PUBLIC / "threshold.json"
CALIBRATION = LOCAL / "dev.jsonl.gz"
PARTS = ("outside", *earlier.PARTS)
BRANCH = "regions"


def signature():
    return (
        bindings()
        | earlier.signature()
        | {
            f: sha(f)
            for f in [
                "research/emit_stream_regions.py",
                "research/stream_regions_material.py",
                "research/emit_stream_contrast.py",
                "research/emit_stream_print.py",
                "radial/stream_regions.py",
                "research/grade_stream_regions.py",
            ]
        }
    )


class Dev:
    def __init__(self, detector):
        self.detector = detector

    def both(self, page):
        return None, self.detector.propose(page)


def trial(fit):
    if not fit or sha(FIT) != fit or sha(EARLIER) != EARLY:
        raise ValueError("Unverified terminal fit or control")
    h = read(FIT)
    if (
        h["inputs"] != bindings()
        or h["mode"] != "fit"
        or h["plan"] != PLAN
        or h["old"] != OLD
        or h["batches"] != STEPS
        or h["parameters"] > 130000
        or sha(ART) != h["files"]["art"]
        or sha(TRIAL) != h["files"]["preflight"]
        or sha(NET) != h["files"]["weights"]
    ):
        raise ValueError("Region fit changed")
    old = read(EARLIER)
    if (
        old["book"] != PRIOR
        or old["bindings"] != earlier.signature()
        or sha(earlier.CONFIG) != old["selection"]
    ):
        raise ValueError("Wrong control")
    for k, v in old["files"].items():
        if sha(earlier.archive(k)) != v:
            raise ValueError("Control archive changed")
    # The three controls on the first three cohorts are the original records.
    check, contrast = earlier.model(old["fit"])
    controls = dict(baseline=check.detector, check=check, contrast=contrast)
    for label, detector in controls.items():
        detector.threshold = old["thresholds"][label]
    return controls, Regions.load(NET, expected=h["files"]["weights"], threshold=0.5)


def calibrate(fit, net):
    dev = read(earlier.CONFIG)
    old = load_rows(earlier.CALIBRATION, dev["dev"])
    rows = []
    for a, b in zip(calibration(Dev(net)), old, strict=True):
        if (
            any(a[k] != b[k] for k in ("id", "source", "view"))
            or [list(t) for t in a["gold"]] != b["gold"]
        ):
            raise ValueError("changed calibration example")
        rows.append(a)
    assert len(rows) == 218
    choice = optimize(rows)
    write(
        CONFIG,
        dict(
            fit=fit,
            dev=save_rows(CALIBRATION, rows),
            seed=DEV,
            default=choice,
            rows=len(rows),
            study=PLAN,
            reference=dev["dev"],
        ),
    )
    net.threshold = choice["threshold"]
    print("threshold", sha(CONFIG), choice, flush=True)
    return choice["threshold"]


def source(part, pin):
    if pin != BOOK:
        raise ValueError("wrong work set")
    return inputs(pin) if part == "outside" else earlier.source(part, PRIOR)


def archive(part):
    if part not in PARTS:
        raise ValueError("unregistered subset")
    return LOCAL / (part + ".jsonl.gz")


def method(net, pic, joint):
    begin = time.perf_counter()
    marks = net.candidates(pic)
    first = time.perf_counter() - begin
    row = record(pic, marks, joint)
    return row, [first, time.perf_counter() - begin]


def main(fit, book):
    start = time.perf_counter()
    cg = cpu()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    app = QApplication([])
    assert app and not SEAL.exists() and not CONFIG.exists()
    if book != BOOK:
        raise ValueError("Supply independent roster pin")
    verify(book)
    pins = signature()
    controls, net = trial(fit)
    _, joint = language()
    default = calibrate(fit, net)
    previous = read(EARLIER)
    files = {}
    timing = {}
    for part in PARTS:
        rows = []
        engines = [(BRANCH, net)]
        old = None
        if part == "outside":
            engines += list(controls.items())
        else:
            old = load_rows(earlier.archive(part), previous["files"][part])
        for i, (addr, pic) in enumerate(source(part, book)):
            o = next(old) if old is not None else None
            if o is not None:
                assert all(addr[k] == o[k] for k in ["id", "source"])
            arms = {} if o is None else o["arms"].copy()
            rates = {}
            # A rotating order prevents the first method always paying startup.
            order = engines[i % len(engines) :] + engines[: i % len(engines)]
            for name, detector in order:
                arms[name], rates[name] = method(detector, pic, joint)
            rows.append(dict(**addr, arms=arms, elapsed=rates))
            if (i + 1) % 60 == 0:
                print(part, i + 1, round(time.perf_counter() - start, 2), flush=True)
        if old is not None:
            assert next(old, None) is None
        files[part] = save_rows(archive(part), rows)
        timing[part] = {}
        for k, _ in engines:
            r = np.array([v["elapsed"][k] for v in rows])
            timing[part][k] = dict(
                n=len(r), median=np.median(r, axis=0).tolist(), seconds=r.sum(0).tolist()
            )
    if pins != signature():
        raise ValueError("source drift")
    write(
        SEAL,
        dict(
            fit=fit,
            book=book,
            early=EARLY,
            study=PLAN,
            rules=RULES,
            files=files,
            selection=sha(CONFIG),
            thresholds=dict(**previous["thresholds"], regions=default),
            bindings=pins,
            timing=timing,
            cost=receipt(cg, start),
        ),
    )
    print("closed", sha(SEAL), read(SEAL)["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
