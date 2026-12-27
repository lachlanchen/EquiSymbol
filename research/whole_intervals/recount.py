"""Replay on full RGB-position matches through a second typesetting route."""

from collections import Counter, defaultdict
from itertools import product
import zipfile
import sys
import numpy as np
from research.twin_print import draw
from research.ink_span import panels
from research.ink_span.recount import originals, stamp, authentic
from . import study as w, grade, read
from .study import s, c


def contrast(summary, matrix):
    N = summary["documents"]
    resampler = np.random.default_rng(20270105).choice(N, size=(10000, N), replace=True)
    wins = {}
    for key, value in matrix.items():
        book = np.array(value, dtype=np.int64).reshape(N, 2, 2)
        whole = book.min(axis=(1, 2))
        result = summary["all"][key]
        assert int(whole.sum()) == result["pages"]
        if key == "typed":
            assert book[:, :, 0].sum() == result["total"]
        else:
            assert book.sum() == result["total"]
            assert np.array_equal(book.sum((0, 1)), result["each"])
            assert np.array_equal(book.min(1).sum(0), result["both"])
            assert book.min(2).sum() == result["question_both"]
        wins[key] = whole
    for name, v in summary["paired"].items():
        u, w = name.split("_vs_")
        d = wins[u] - wins[w]
        assert v["wins"] == int((d > 0).sum()) and v["losses"] == int((d < 0).sum())
        assert abs(float(d.mean()) - v["delta"]) < 1e-14
        span = np.percentile(d[resampler].sum(1), [2.5, 97.5]) / N
        assert np.max(abs(span - v["interval"])) < 1e-14
    return len(summary["paired"])


def main(pin):
    t, b = w.begin(
        "recount",
        w.path("result"),
        w.R / "recount.py",
        w.R / "grade.py",
        w.R / "read.py",
        s.R / "recount.py",
        s.R / "grade.py",
        "research/whole_passage/grade.py",
        "research/novel_pages/grade.py",
        "research/unseen_exams/grade.py",
        "research/twin_print/draw.py",
        "equisymbol/visual_dialogue/reading.py",
    )
    result = w.read("result", pin)
    rows, answers, vision, prior, _ = grade.join(result["closed"])
    orig = originals()
    ledger = {
        (p["corpus"], p["i"], p["j"], p["face"]): p
        for p in c.consume(grade.FLAGS, result["observations"])
    }
    entries = defaultdict(list)
    for r in c.consume(read.LEDGER, vision["ledger"]):
        entries[r["corpus"], r["i"], r["j"], r["face"]].append(r)
    matrix = {k: defaultdict(list) for k in panels.SIZES}
    checks = Counter()
    with zipfile.ZipFile(read.OUTPUT) as outputs:
        for row in rows:
            name, i = row["corpus"], row["i"]
            dest = matrix[name]
            for j, f in product((0, 1), s.STYLES):
                key = name, i, j, f
                case = ledger[key]
                ok = orig[name][i, j, f]
                assert ok == case["plane"]
                dest["plane"].append(ok)
                older = prior[key]["outputs"]["predict_normal"]["exact"]
                assert older == case["previous"]
                dest["previous"].append(older)
                size = draw.page(row["passage"], row["queries"][j], f).size
                targets = authentic(row["passage"], answers[name, i, j], f, size)
                checks["sheets"] += 1
                for rec in entries[key]:
                    question = rec["arm"] + "_" + rec["view"]
                    value = stamp(rec["reply"], outputs, size)
                    hit = value in targets
                    assert hit == case["outputs"][question]["exact"]
                    dest[question].append(hit)
                    checks["responses"] += 1
                    checks["rendered"] += int(value is not None)
                    checks["exact"] += int(hit)
            if not (i + 1) % 50:
                print("verified", name, i + 1, dict(checks), flush=True)
    assert checks["sheets"] == 1100 and checks["responses"] == 6600
    total = sum(contrast(result["corpora"][k], matrix[k]) for k in panels.SIZES)
    assert total == 10
    w.emit(
        "recount",
        t,
        b,
        result=pin,
        checks=checks,
        intervals=total,
        matched=True,
        qualified=result["qualified"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
