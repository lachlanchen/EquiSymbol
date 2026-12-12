"""Inspect geometry and label projection on the 12 development books only."""

from __future__ import annotations

import sys
import time
from dataclasses import asdict
from collections import defaultdict

import numpy as np

from research.stream_ancient_material import (
    dev,
    inputs,
    PUBLIC,
    LOCAL,
    sha,
    read,
    write,
    cpu,
    receipt,
    key,
    roster,
)
from research.stream_exam_kit import save_rows, load_rows
from research.check_stream_ancient_camera import load as load_camera, metric, scores, BASE, OPTICS
from radial.stream_vision import image_from
from radial.stream_letterpress import deink
from radial.stream_print_columns import Columns, Policy, positions, read_boxes

ROSTER = "aa1161a35a3cf0fdb9286fcc09f51c5f3a3aecd18f8a1afe4427e8cf22e79249"
BASELINE = "66ca0d37927f316b0425cc4288892db691ed05a4be8a1793092ed24d5b242f90"
FIT = PUBLIC / "fit.json"
RULES = PUBLIC / "cells.md"
SELECTION = PUBLIC / "selection.json"
TUNING = LOCAL / "tuning.jsonl.gz"


def checked(path, expected):
    if not expected or sha(path) != expected:
        raise ValueError("Wrong receipt " + str(path))
    return read(path)


def fit_bytes(fitpin):
    fit = checked(FIT, fitpin)
    if fit["train"]["steps"] != 6144 or fit["policy"] != sha(RULES) or fit["restored_error"] != 0:
        raise ValueError("Unexpected fit")
    for k, h in fit["code"].items():
        assert sha(k) == h
    return fit["files"]["cells.safetensors"]


def detector(agent, fit, policy):
    return Columns.load(agent.model.camera.reader, LOCAL / "cells.safetensors", fit_bytes(fit), policy)


def bindings():
    paths = [
        "radial/stream_" + s + ".py"
        for s in (
            "print_columns",
            "single_ctc",
            "letterpress",
            "vision",
            "unified",
            "tape",
            "capture",
            "folio",
            "exchange",
            "reader",
            "factor_code",
        )
    ]
    return {
        str(p): sha(p)
        for p in paths
        + [
            "research/calibrate_stream_columns.py",
            "research/stream_ancient_material.py",
            "research/check_stream_ancient_camera.py",
            "research/stream_exam_kit.py",
            "research/emit_stream_inline.py",
            PUBLIC / "plan.md",
            RULES,
            PUBLIC / "roster.json",
            PUBLIC / "images.json",
            PUBLIC / "diagnosis.json",
            PUBLIC.parent / "optical-lock.json",
            PUBLIC.parent / "desk/model.json",
            "radial/glyph_line.py",
        ]
    }


def verify_selection(pin):
    choice = checked(SELECTION, pin)
    if (
        choice["roster"] != ROSTER
        or choice["parent"] != BASE
        or choice["optics"] != OPTICS
        or choice["bindings"] != bindings()
        or choice["weights"] != fit_bytes(choice["fit"])
    ):
        raise ValueError("Development choice changed")
    return choice


def book_values(rows, metric="standard"):
    if len(rows) % 2:
        raise ValueError("Only complete books")
    return [
        sum(r[metric]["edits"] for r in rows[i : i + 2])
        / max(1, sum(r[metric]["n"] for r in rows[i : i + 2]))
        for i in range(0, len(rows), 2)
    ]


def display(rows):
    return dict(
        scores=scores(rows), mean_book_cer=float(np.mean(book_values(rows))), per_book=book_values(rows)
    )


def summarize(rows):
    return dict(
        **display([x["score"] for x in rows]),
        pages=len(rows),
        elapsed=sum(r["elapsed"] for r in rows),
        deferred=sum(x["deferred"] for x in rows),
        opened=sum(sum(z[2] for z in r["decoded"]) for r in rows),
        boxes=sum(len(r["boxes"]) for r in rows),
    )


def compare(rows, old, identities):
    summary = {k: summarize(v) for k, v in rows.items()}
    best = min(summary, key=lambda k: (summary[k]["mean_book_cer"], summary[k]["elapsed"], k))
    diff = old["mean_book_cer"] - summary[best]["mean_book_cer"]
    use = best if diff >= 0.05 else "camera"
    return dict(
        alternatives=summary,
        policies={k: asdict(v) for k, v in identities.items()},
        original=old,
        best=best,
        improvement=diff,
        selected=use,
    )


def run(pin):
    t = time.perf_counter()
    cg = cpu()
    if SELECTION.exists() or TUNING.exists():
        raise FileExistsError("Preserve inspected outputs")
    roster(ROSTER)
    old = checked(PUBLIC / "diagnosis.json", BASELINE)
    assert old["study"] == ROSTER and old["model"] == BASE and old["optics"] == OPTICS
    prior = list(load_rows(LOCAL / "dev-original.jsonl.gz", old["private"]))
    assert scores([x["score"] for x in prior]) == old["scores"]
    original = display([x["score"] for x in prior])
    identities = {}
    bind = bindings()
    model = load_camera()
    records = defaultdict(list)
    try:
        layer = detector(model, pin, Policy())
        for (x, raw), (r, _, _, ref), base in zip(
            inputs(ROSTER, "dev"), dev(ROSTER), prior, strict=True
        ):
            assert (
                x == r and x["image"] == base["input"] and base["score"] == metric(ref, base["message"])
            )
            image = image_from(raw)
            tic = time.perf_counter()
            ink = deink(image)
            dcost = time.perf_counter() - tic
            for scale in [1024, 768, 1408]:
                start = time.perf_counter()
                cand = layer.propose(image, scale)
                elapsed = dcost + time.perf_counter() - start
                for cut in [0.45, 0.62, 0.77]:
                    for tag, (width, views) in {
                        "plate": (0.98, (26,)),
                        "trim": (1.0, (-26,)),
                        "joint": (1.0, (24, 28, -26)),
                    }.items():
                        ident = f"{scale}-{round(100*cut)}-{tag}"
                        rules = Policy(scale=scale, floor=cut, views=views, expand=width)
                        identities[ident] = rules
                        tt = time.perf_counter()
                        boxes = positions(cand, image.size, rules)
                        readings = list(read_boxes(layer.reader.line, ink, boxes, views))
                        capture = layer.capture(image, boxes, readings)
                        duration = elapsed + time.perf_counter() - tt
                        if capture:
                            capture.verify()
                        word = capture.view.text if capture else base["message"]
                        score = metric(ref, word)
                        records[ident].append(
                            dict(
                                image=r["image"],
                                ordinal=r["ordinal"],
                                message=word,
                                sha=key(word),
                                elapsed=duration + (0.0 if capture else base["elapsed"]),
                                deferred=not bool(capture),
                                boxes=[asdict(b) for b in boxes],
                                decoded=readings,
                                score=score,
                            )
                        )
            norm = {k: v[-1]["score"]["standard"] for k, v in records.items()}
            best = min(norm, key=lambda k: norm[k]["edits"])
            print(
                r["ordinal"],
                norm[best]["n"],
                norm[best]["given"],
                norm[best]["edits"],
                best,
                round(time.perf_counter() - tic, 2),
                flush=True,
            )
    finally:
        model.close()
    decision = compare(records, original, identities)
    assert bind == bindings() and len(records) == 27 and all(len(v) == 24 for v in records.values())
    freeze = save_rows(TUNING, (dict(arm=tag, **x) for tag in records for x in records[tag]))
    write(
        SELECTION,
        dict(
            **decision,
            fit=pin,
            weights=fit_bytes(pin),
            roster=ROSTER,
            comparison=BASELINE,
            parent=BASE,
            optics=OPTICS,
            bindings=bind,
            hardware=receipt(cg, t),
            private=freeze,
        ),
    )
    print("selected", sha(SELECTION), decision["selected"], decision["improvement"], receipt(cg, t))


if __name__ == "__main__":
    run(sys.argv[1])
