"""Reconstruct pair enrollment. Verify all decisions by ordered single-row searches."""

from collections import Counter
from fractions import Fraction
import sys
from zipfile import ZipFile
import cv2
import numpy as np

from research.bilingual_evidence import source, edition, frame, seal as first
from research.conditional_ink import seal as earlier
from . import study as s, emit
from .study import c


MODES = ("question", "corrected", "blank", "answer", "exchanged")


def exact(values, i):
    return Fraction.from_float(float(values[i]))


def reference(boxes, x, y):
    """Enumerate first sites in descending score. No stop/edge sweeps."""
    if len(boxes) == 0:
        return None
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    order = np.lexsort((np.arange(len(y)), -y))
    a, b, d, e = boxes[order].T
    bound = exact(y, order[0])
    score = None
    for i in np.lexsort((np.arange(len(x)), -x)):
        u = exact(x, i)
        if score is not None and u + bound < score[0]:
            break
        x0, y0, x1, y1 = boxes[i]
        choices = (np.minimum(d, x1) <= np.maximum(a, x0)) | (
            np.minimum(e, y1) <= np.maximum(b, y0)
        )
        k = int(choices.argmax())
        if choices[k]:
            j = order[k]
            term = (u + exact(y, j), -int(i), -int(j))
            if score is None or term > score:
                score = term
    return None if score is None else (-score[1], -score[2])


def recalc(data, mode, k):
    r = data[k]
    b = r["blank"].astype("d")
    q = b + r["question"].astype("d")
    y = r["answer"].astype("d")
    return dict(
        question=q,
        blank=b,
        answer=b + y,
        corrected=q + y,
        exchanged=q + data[1 - k]["answer"].astype("d"),
    )[mode]


def check_one(pair, rec, rows, raw, archive, stats, wall):
    turns = [raw[i][0] for i in pair]
    data = [raw[i][1] for i in pair]
    r = rows[pair[0]]
    assert rec["language"] == r["language"] and sorted(rec["arms"]) == sorted(MODES)
    origin = np.asarray(source.photo(archive, r))
    seen = {}
    for i, expected, turn in zip(pair, rec["turns"], turns, strict=True):
        assert rows[i]["language"] == r["language"] and rows[i]["rgb"] == r["rgb"]
        assert expected == frame.record(rows[i]) | {
            "writer": turn["answer"],
            "arrays": turn["arrays"],
            "question": turn["cue"]["question"]["sha"],
            "reply": turn["cue"]["answer"]["sha"],
        }
    boxes = data[0]["boxes"]
    assert len(boxes) == rec["sites"] and np.array_equal(boxes, data[1]["boxes"])
    wall["photo"] += rec["ns"]["photo"]
    for mode, arms in rec["arms"].items():
        x, y = (recalc(data, mode, k) for k in (0, 1))
        independent = (int(x.argmax()), int(y.argmax()))
        answer = reference(boxes, x, y)
        assert set(arms) == {"independent", "separated"}
        for kind, expected in (("independent", independent), ("separated", answer)):
            pair_answers = arms[kind]
            if expected is None:
                assert pair_answers is None
                stats[mode]["impossible"] += 1
                continue
            for j, hit in zip(expected, pair_answers, strict=True):
                assert hit["choice"] == j and hit["box"] == boxes[j].tolist()
                first.verify_crop(origin, hit, seen)
                stats[mode]["verified_pixels"] += 1
        if mode != "exchanged":
            assert arms["independent"] == [turn["arms"][mode] for turn in turns]
        stats[mode]["decisions"] += 1
        stats[mode]["ordered_pairs"] += len(x) * len(y)
        stats[mode]["moved"] += int(answer != independent)
        stats[mode]["independent_tie"] += sum(
            int((z == z.max()).sum() > 1) for z in (x, y)
        )
        for k, ns in rec["ns"][mode].items():
            wall[mode + "_" + k] += ns
    stats["pixels"]["distinct_within_pair"] += len(seen)


def receive(pin):
    doc, bind = s.read("emit", pin)
    assert doc["test_references"] is False and tuple(doc["modes"]) == MODES
    rows, dense, w = earlier.closed(doc["previous"])
    assert w.items() <= bind.items()
    counters = {}
    for r in rows:
        k = (r["rgb"], r["language"])
        counters.setdefault(k, []).append(r["ordinal"])
    pairs = [tuple(x[:2]) for x in counters.values() if len(x) > 1]
    assert list(sorted(pairs)) == pairs
    _, population = emit.roster(rows)
    assert doc["population"] == population
    for lang in ("all", "en", "zh"):
        part = [p for p in pairs if lang in ("all", rows[p[0]]["language"])]
        h = population[lang]
        assert h["pairs"] == len(part)
        assert h["paired_photos"] == len(set(rows[p[0]]["rgb"] for p in part))
        assert h["single"] + 2 * h["pairs"] + h["beyond_two"] == h["questions"]
    records = list(c.consume(emit.RESULT, doc["private"]))
    assert len(records) == len(pairs)
    return rows, dense, pairs, records, bind


def main(pin):
    t = s.begin("seal")
    cv2.setNumThreads(1)
    rows, dense, pairs, records, b = receive(pin)
    raw = emit.acquire(rows, dense, pairs)
    stats = {k: Counter() for k in (*MODES, "pixels")}
    ns = Counter()
    with ZipFile(edition.original("test.zip")) as photos:
        for pair, rec in zip(pairs, records, strict=True):
            check_one(pair, rec, rows, raw, photos, stats, ns)
    s.publish(
        "seal",
        t,
        b | c.pins([s.R / "seal.py"]),
        emit=pin,
        verified=len(pairs),
        checks=stats,
        ns=ns,
        test_references=False,
    )


def closed(pin):
    doc, b = s.read("seal", pin)
    rows, _, pairs, records, h = receive(doc["emit"])
    assert (
        h.items() <= b.items()
        and doc["verified"] == len(pairs)
        and doc["test_references"] is False
    )
    return rows, pairs, records, b


if __name__ == "__main__":
    main(*sys.argv[1:])
