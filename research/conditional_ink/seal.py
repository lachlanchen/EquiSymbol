"""Close both visual fields before evaluating either. No model, targets or text scores."""

from collections import Counter
from fractions import Fraction
from zipfile import ZipFile
import sys
import cv2
import numpy as np

from equisymbol.visual_dialogue import conditional_ink as m, search_ink
from research.bilingual_evidence import edition, source, frame, write, seal as reference
from . import study as s, emit
from .study import c


def eligible(frame):
    a, b, x, y = frame
    return np.asarray(
        [
            i
            for i in range(6400)
            if (i % 80 + 1) * 8 > a
            and (i % 80) * 8 < x
            and (i // 80 + 1) * 8 > b
            and (i // 80) * 8 < y
        ],
        np.int32,
    )


def combination(d):
    u, a, b, g, h, p = [
        d[k].astype(np.float64)
        for k in ("blank", "question", "answer", "foreign_q", "foreign_y", "location")
    ]
    z = p * 1.35
    return dict(
        blank=u,
        question=u + a,
        answer=u + b,
        corrected=(u + a) + b,
        doubled=(u + a) + (u + b),
        exchanged=(u + a) + h,
        answer_foreign=u + h,
        question_foreign=u + g,
        exchange_question=(u + b) + g,
        map=u + z,
        combined=u + b + z,
        combined_doubled=(u + z) + (u + b),
        combined_foreign=u + h + z,
    )


def verify(arms, stored, marks):
    assert set(marks) == {"corrected", "combined"}
    for k, r in (("corrected", "doubled"), ("combined", "combined_doubled")):
        t = marks[k]
        i = stored[k]["choice"]

        def check(name):
            a = arms[name]
            j = int(np.argmax(a))
            assert j == stored[name]["choice"]
            return Fraction(float(a[i])) - Fraction(float(np.sort(a)[-2]))

        g = min(check(k), check(r))
        if stored[r]["choice"] != i or g <= 0:
            assert t is None
        else:
            assert i == t["choice"]
            assert Fraction(int(t["numerator"]), int(t["denominator"])) == g / 2


def row_scores(d, turn):
    assert len(d["ids"]) == turn["sites"] and np.array_equal(
        eligible(turn["paper"]), d["ids"]
    )
    boxes = d["boxes"]
    assert (
        (boxes[:, :2] >= 0).all()
        and (boxes[:, 2:] <= turn["size"]).all()
        and (boxes[:, 2:] > boxes[:, :2]).all()
    )
    law = combination(d)
    assert set(turn["arms"]) == set(law) == set(emit.ARMS)
    for k, x in law.items():
        assert x.dtype == np.float64 and np.isfinite(x).all()
        j = int(np.flatnonzero(x == np.max(x))[0])
        out = turn["arms"][k]
        assert out["choice"] == j and out["box"] == boxes[j].tolist()
    verify(law, turn["arms"], turn["proof"])


def original(p, fields, record):
    # A second implementation on every selected candidate, the first 16 grids
    # in full, and equally spaced probes over each remaining grid.
    n = p["sites"]
    probes = (
        np.arange(n)
        if p["ordinal"] < 16
        else np.unique(
            [item["choice"] for item in p["arms"].values()]
            + np.linspace(0, n - 1, 37, dtype=int).tolist()
        )
    )
    want = search_ink.log_map(fields["boxes"][probes], p["size"], *write.field(record))
    dif = float(np.max(np.abs(fields["location"][probes] - want)))
    if not dif < 1e-11:
        raise ArithmeticError("Original distribution disagreement")
    return len(probes), dif


def checks(p, d, photo, rows, answers, packets, count):
    i = p["ordinal"]
    src = rows[i]
    j = src["donor"]
    assert p["donor"] == j and i != j and src["language"] == rows[j]["language"]
    assert rows[j]["rgb"] != src["rgb"]
    assert p["answer"] == answers[i]["packet"] and p["foreign"] == answers[j]["packet"]
    inputs = emit.view(src, rows[j], packets[i], packets[j])
    assert inputs.keys() == p["cue"].keys()
    for k, slot in inputs.items():
        question = k in ("question", "foreign_q")
        raw = m.cue(
            m.question(slot) if question else m.answer(slot), 3 if question else 1
        )
        ink = bool((raw < 238).any())
        assert p["cue"][k] == dict(sha=c.digest(raw.tobytes()), present=ink)
        if not ink:
            assert np.all(d[k] == 0.0)
            count["empty_" + k] += 1
    view = frame.plane(photo)
    assert list(view.size) == p["view"] == answers[i]["view"]
    assert m.photograph(view)[2].tolist() == p["paper"]
    row_scores(d, p)
    a, err = original(p, d, answers[i])
    count["probes"] += a
    seen = {}
    pixels = np.asarray(photo)
    for out in p["arms"].values():
        reference.verify_crop(pixels, out, seen)
        count["crops"] += 1
    count["unique_within"] += len(seen)
    count["sites"] += p["sites"]
    count["questions"] += 1
    return err


def reads(pin):
    release, b = s.read("emit", pin)
    rows, prior, training, more = emit.load(release["fit"], release["writer"])
    assert more.items() <= b.items() and not release["test_references"]
    assert (
        release["projection"] == prior["projection"]
        and release["weights"] == training["weights"]
    )
    return rows, prior, release, b


def main(pin):
    t = s.begin("seal")
    cv2.setNumThreads(1)
    rows, prior, release, b = reads(pin)
    b.update(c.pins([s.R / "seal.py", s.earlier.R / "seal.py"]))
    answers = write.answers(rows, prior)
    packets = write.packets(rows, prior)
    count = Counter()
    worst = 0.0
    with ZipFile(edition.original("test.zip")) as photos:
        for batch, path in frame.groups(emit.PATH, rows, release, pixels=True):
            with ZipFile(path) as z:
                assert z.namelist() == ["r%05d.npz" % p["ordinal"] for p in batch]
                for p in batch:
                    i = p["ordinal"]
                    d = emit.arrays(z, i, p["arrays"])
                    err = checks(
                        p,
                        d,
                        source.photo(photos, rows[i]),
                        rows,
                        answers,
                        packets,
                        count,
                    )
                    worst = max(worst, err)
                    if (i + 1) % 500 == 0:
                        print("verified", i + 1, worst, flush=True)
    assert count["questions"] == s.earlier.N and count["crops"] == s.earlier.N * len(
        emit.ARMS
    )
    s.publish(
        "seal",
        t,
        b,
        emit=pin,
        writer=release["writer"],
        fit=release["fit"],
        no_test_reference=True,
        projection=prior["projection"],
        observed=dict(count),
        max_log_affinity_error=worst,
    )


def closed(pin):
    doc, b = s.read("seal", pin)
    assert (
        doc["observed"]["crops"] == s.earlier.N * len(emit.ARMS)
        and doc["no_test_reference"]
    )
    rows, prior, release, more = reads(doc["emit"])
    assert (
        more.items() <= b.items()
        and doc["writer"] == release["writer"]
        and doc["fit"] == release["fit"]
    )
    return rows, release, b


def native(rows, doc):
    yield from frame.items(emit.PATH, rows, doc, pixels=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
