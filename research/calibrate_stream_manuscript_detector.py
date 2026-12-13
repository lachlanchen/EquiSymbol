"""Choose the coordinate projection on 25 development pages. No spellings."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import replace, asdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
import sys
import time

import cv2
import numpy as np
from radial.stream_print_columns import Columns, Policy, positions
from research import train_stream_manuscript_detector as trainer
from research import stream_manuscript_order as pairing
from research.train_stream_manuscript_detector import AT, ROOT, PUB
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.prepare_stream_manuscript_views import observations

CALIBRATION = PUB / "choice.json"
ROWS = ROOT / "calibration.jsonl.gz"
SCALES = (768, 1024, 1280, 1408, 1664)
CUTOFF = (40, 50, 60, 70, 77, 83)
MARGINS = (92, 100, 108)
STOCK = (0, 1408, 77, 100)


def files():
    return {
        path: sha(path)
        for path in (
            "research/calibrate_stream_manuscript_detector.py",
            "research/stream_manuscript_order.py",
            "research/stream_exam_kit.py",
            "radial/stream_print_columns.py",
            "radial/stream_letterpress.py",
            "evidence/stream-v1/theory/page-order.json",
        )
    }


@lru_cache(None)
def policy(scale, floor, expand):
    d = read(PUB.parent / "routing/camera.json")["plan"]["policy"]
    assert (d["scale"], round(d["floor"] * 100), round(d["expand"] * 100)) == STOCK[1:]
    return replace(Policy(**d), scale=scale, floor=floor / 100.0, expand=expand / 100.0)


def load(settings, fit):
    step, scale, floor, expand = settings
    return Columns.load(
        None, trainer.model_file(step), fit["states"][str(step)], policy(scale, floor, expand)
    )


def key(k):
    return "/".join(map(str, k))


def choose(records):
    counts = defaultdict(lambda: defaultdict(Counter))
    for row in records:
        groups = counts[tuple(row["settings"])]
        groups[row["group"]].update(row["counts"])
    grid = list(product((0, *AT), SCALES, CUTOFF, MARGINS))
    assert set(counts) == set(grid) and len(records) == len(grid) * 25
    summary = {}
    order = {}
    for k in grid:
        a = counts[k]
        assert len(a) == 2 and sum(z["labels"] for z in a.values()) == 5385
        measure = {g: Fraction(2 * z["ordered"], z["labels"] + z["returned"]) for g, z in a.items()}
        macro = sum(measure.values()) / len(measure)
        update, scale, threshold, expansion = k
        order[k] = (-macro, scale, -threshold, abs(100 - expansion), expansion, update)
        summary[key(k)] = dict(
            books={g: float(z) for g, z in measure.items()},
            macro=float(macro),
            counts=dict(sum(a.values(), Counter())),
        )
    common = min((k for k in grid if k[0] == 0), key=order.get)
    adapted = min((k for k in grid if k[0] != 0), key=order.get)
    arms = dict(
        published=STOCK,
        calibrated=common,
        adapted=adapted,
        geometry=(0, *adapted[1:]),
        weights=(adapted[0], *STOCK[1:]),
    )
    return dict(arms={name: list(k) for name, k in arms.items()}, settings=summary)


def verify(pin):
    if not __debug__ or not pin or sha(CALIBRATION) != pin:
        raise ValueError("require original development choice")
    d = read(CALIBRATION)
    assert d["source"] == files()
    trained = trainer.verify(d["fit"])
    data = list(load_rows(ROWS, d["records"]))
    assert choose(data) == d["decision"]
    assert d["policy"] == json.loads(
        json.dumps({name: asdict(policy(*k[1:])) for name, k in d["decision"]["arms"].items()})
    )
    return d, trained


def calibrate(fit):
    start = time.perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    assert __debug__ and not CALIBRATION.exists() and not ROWS.exists()
    bindings = files()
    doc = trainer.verify(fit)
    cases = list(observations("dev"))
    assert len(cases) == 25 and len({m["source"] for m, _, _ in cases}) == 25
    assert not (set(read(trainer.src.INDEX)["train"]) & {c["row"] for c, _, _ in cases})
    entries = []
    for update in (0, *AT):
        network = load((update, *STOCK[1:]), doc)
        for dim in SCALES:
            for m, image, rect in cases:
                allproposals = network.propose(image, dim)
                assert np.all(np.isfinite(allproposals))
                gt = pairing.xyxy(rect)
                for limit, stretch in product(CUTOFF, MARGINS):
                    settings = (update, dim, limit, stretch)
                    marks = positions(allproposals, image.size, policy(dim, limit, stretch))
                    data = pairing.measure(gt, [b.rect for b in marks], ordered_only=True)
                    entries.append(
                        dict(
                            settings=settings,
                            row=m["row"],
                            source=m["source"],
                            group=m["group"],
                            counts=data,
                        )
                    )
            print("development", update, dim, round(time.perf_counter() - start, 2), flush=True)
    summary = choose(entries)
    configs = {k: asdict(policy(*opt[1:])) for k, opt in summary["arms"].items()}
    assert bindings == files()
    write(
        CALIBRATION,
        dict(
            fit=fit,
            source=bindings,
            decision=summary,
            policy=configs,
            records=save_rows(ROWS, entries),
            resources=receipt(cg, start),
        ),
    )
    verify(sha(CALIBRATION))
    print("calibration", sha(CALIBRATION), summary["arms"], flush=True)


if __name__ == "__main__":
    calibrate(*sys.argv[1:])
