"""Open the checked page roster only after the 252 predictions are committed."""

from __future__ import annotations

import argparse
from collections import Counter
import os
import resource
import time
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from research.emit_stream_plates import SEAL, SOURCE, DECISIONS, IMAGES, bindings, verify_images, project
from research.review_stream_plates import marked_sources
from research.stream_plate_sources import PUBLIC, PRIVATE, BOOKS, sha, read, write, records, acquire
from research.train_stream_plates import FIT, GOLD, aggregate, page

REPORT = PUBLIC / "result.json"
CASES = PRIVATE / "grades.json"
NAMES = ("sensor", "camera", "exchange")
SEED = 881201


def bootstrap(records):
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = 10000
    scores = np.zeros((draws, len(NAMES), 3), dtype="i8")
    for book in BOOKS:
        group = np.asarray(
            [
                [[row[k][m] for m in ("marks", "items", "match")] for k in NAMES]
                for row in records
                if row["book"] == book
            ],
            np.int64,
        )
        if len(group) < 2:
            raise ValueError("Book missing from interval")
        index = rng.integers(len(group), size=(draws, len(group)))
        scores += group[index].sum(1)
    f = 2 * scores[:, :, 2] / np.maximum(1, scores[:, :, 0] + scores[:, :, 1])
    return {k: np.quantile(f[:, 0] - f[:, a], [0.025, 0.975]).tolist() for a, k in enumerate(NAMES) if a}


def scale(guest, size):
    w, h = size
    mx, my = guest["size"]
    return [
        [int(round(i * d)) for i, d in zip(x["box"], (w / mx, h / my, w / mx, h / my))]
        for x in guest["items"]
    ]


def check(truth, boxes):
    # Independent adjacency uses only integer areas. At threshold .50,
    # two times intersection is at least the union.
    rel = np.zeros((len(truth), len(boxes)), np.uint8)
    for i, r in enumerate(truth):
        x, y, u, v = r["box"]
        for j, (a, b, c, d) in enumerate(boxes):
            inter = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
            if 3 * inter >= (c - a) * (d - b) + (u - x) * (v - y):
                rel[i, j] = 1
    if not rel.size:
        return 0
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(rel)) >= 0))


def summaries(ledger):
    groups = {}
    for key in ("test", "control"):
        seq = [q for q in ledger if q["part"] == key]
        durations = [q["wall"] for q in seq]
        bybook = {}
        for book in sorted(set(v["book"] for v in seq)):
            n = np.array([len(q["items"]) for q in seq if q["book"] == book])
            bybook[book] = dict(
                pages=int(n.size),
                items=int(n.sum()),
                one=int((n == 1).sum()),
                active=int((n >= 2).sum()),
            )
        groups[key] = dict(
            books=bybook,
            items=sum(len(q["items"]) for q in seq),
            pages=len(seq),
            active=sum(len(q["items"]) >= 2 for q in seq),
            seconds=float(sum(durations)),
            median=float(np.median(durations)),
            p95=float(np.quantile(durations, 0.95)),
        )
    groups["camera_seconds"] = sum(q["camera"]["wall"] for q in ledger if "camera" in q)
    return groups


def grade(pin):
    start = time.monotonic()
    if CASES.exists() or REPORT.exists():
        raise FileExistsError("Keep previous results")
    if not pin or sha(SEAL) != pin:
        raise ValueError("Expected complete output freeze")
    release = read(SEAL)
    if (
        bindings(release["fit"]) != release["bindings"]
        or sha(DECISIONS) != release["ledger"]
        or sha(IMAGES) != release["replies"]
    ):
        raise ValueError("Intervention after output")
    ledger = read(DECISIONS)
    feeds = (r for part in ("test", "control") for r in records(part, SOURCE))
    verified = 0
    with ZipFile(IMAGES) as store:
        for (src, image), observed in zip(feeds, ledger, strict=True):
            assert all(observed[k] == src[k] for k in ("part", "book", "id", "png", "size"))
            if src["part"] == "test":
                old = observed["camera"]
                assert project(old["boxes"], image.size, old["skew"], old["turns"]) == old["original"]
            verified += verify_images(observed, image, store)
    assert len(ledger) == 252 and verified == release["verified"]
    results = summaries(ledger)
    assert results["test"]["pages"] == 48 and results["control"]["pages"] == 204
    # First reference read, after authenticating all pages and original pixels.
    table = []
    earlier = Counter()
    for i, (r, truth) in enumerate(marked_sources("test", GOLD)):
        item = ledger[i]
        group = [q for q in ledger[:48] if q["book"] == item["book"]]
        index = next(j for j, t in enumerate(group) if t["id"] == r["id"])
        guest = group[(index + 1) % len(group)]
        assert r["id"] == item["id"] and guest["id"] != item["id"]
        if r["earlier"]:
            earlier[r["book"]] += 1
        ink = cv2.integral((np.asarray(acquire(r)) < 186).astype("u1"))
        boxes = dict(
            sensor=[t["box"] for t in item["items"]],
            camera=item["camera"]["original"],
            exchange=scale(guest, item["size"]),
        )
        row = dict(id=r["id"], book=r["book"], guest=guest["id"])
        for k, locations in boxes.items():
            roles = (
                None
                if k == "camera"
                else [q["role"] for q in (item if k == "sensor" else guest)["items"]]
            )
            assess = page(ink, truth, locations, roles)
            if assess["match"] != check(truth, locations):
                raise ValueError("Different count under integer matching")
            row[k] = assess
        table.append(row)
    assert len(table) == 48 and sum(t["sensor"]["marks"] for t in table) == 493
    scores = {k: aggregate([(v["book"], v[k]) for v in table]) for k in NAMES}
    intervals = bootstrap(table)
    score = scores["sensor"]
    gate = dict(
        f1=score["f1"] >= 0.85,
        books=min(o["f1"] for o in score["books"].values()) >= 0.70,
        ink=score["dark_recall"] >= 0.85,
        better_camera=intervals["camera"][0] > 0,
        better_exchange=intervals["exchange"][0] > 0,
        controls=results["control"]["active"] <= 2,
        transport=verified == score["items"] + results["control"]["items"],
    )
    write(CASES, table)
    write(
        REPORT,
        dict(
            code=sha(__file__),
            seal=pin,
            marks=GOLD,
            cases=sha(CASES),
            earlier=earlier,
            deployment=results,
            scores=scores,
            differences95=intervals,
            seed=SEED,
            draws=10000,
            training=release["fit"],
            parameters=read(FIT)["parameters"],
            verified=verified,
            gate=gate,
            use=all(gate.values()),
            elapsed=time.monotonic() - start,
            peak_kib=resource.getrusage(0).ru_maxrss,
            invocation=os.getenv("INVOCATION_ID"),
        ),
    )
    print(
        sha(REPORT),
        {
            k: (s["match"], s["items"], s["f1"], s["dark_recall"], s["complete"])
            for k, s in scores.items()
        },
    )
    print(gate, intervals, results["control"])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("release")
    grade(p.parse_args().release)
