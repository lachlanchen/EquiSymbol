"""Cross-check every answer and the paired intervals in original ledger order."""

from collections import Counter
from unicodedata import normalize
import sys
import numpy as np
from research.mixed_quotes import check, read, write, print_pages, study as prior
from . import study as s, grade, emit
from .study import c


def plain(value):
    return "".join(c for c in normalize("NFKC", value) if not c.isspace())


def test_hit(x, photo, y, drawing):
    if x["status"] != "answered":
        return [0, 0]
    if drawing:
        p = x["interval"]
        match = x["text"] == "\ufffc" and p["stop"] == p["start"] + 1
        anchors = [
            i
            for i, a in zip(photo["positions"], photo["boxes"], strict=True)
            if a == y["ink"][0]
        ]
        ok = int(match and p["start"] in anchors)
        return [ok, ok]
    q = x["text"]
    return [
        int(bool(plain(q)) and "\ufffc" not in q and plain(q) == plain(y["answer"])),
        int(q == y["answer"]),
    ]


def verify(pairs, families, measures):
    # Convert repetitions to family multiplicities to avoid reindexing each score.
    positions = {v: i for i, v in enumerate(sorted(set(families)))}
    inverse = [positions[v] for v in families]
    gen = np.random.Generator(np.random.PCG64(30270604))
    xx = np.asarray(pairs, dtype=np.int32)
    result = np.column_stack(
        (np.all(xx, axis=1), xx[:, 0] + xx[:, 3], xx[:, 1] + xx[:, 2])
    )
    diffs = (result[:, ::5].repeat(5, axis=1) - result).astype(float)
    diffs[:, 5:] /= 2.0
    chunks = []
    n = len(positions)
    for _ in range(100):
        idx = gen.choice(n, size=(100, n))
        weights = np.stack([np.bincount(k, minlength=n) for k in idx])[:, inverse]
        chunks.append((weights @ diffs) / weights.sum(1)[:, None])
    lo, hi = np.quantile(np.concatenate(chunks), [0.025, 0.975], axis=0)
    errors = []
    for offset, name in enumerate(("all4", "drawing", "words")):
        for j, k in enumerate(("before", "change", "writer", "after"), 1):
            record = measures[k][name]
            col = offset * 5 + j
            d = diffs[:, col]
            assert record["gains"] == sum(d > 0) and record["losses"] == sum(d < 0)
            errors.extend(
                [
                    abs(lo[col] - record["low"]),
                    abs(hi[col] - record["high"]),
                    abs(d.mean() - record["difference"]),
                ]
            )
    assert len(errors) == 36 and max(errors) < 1e-12
    improved = bool(lo[2] > 0 and lo[3] > 0 and lo[1] > 0)
    ok = bool(
        improved
        and sum(result[:, 5]) >= 338
        and sum(result[:, 10]) >= 338
        and sum(result[:, 7]) - sum(result[:, 5]) <= 33
    )
    return float(max(errors)), ok


def main(pin):
    t, b = s.begin(
        "check",
        *grade.CODE,
        s.R / "check.py",
        prior.R / "check.py",
        c.check(s.path("grade"), pin),
    )
    doc = s.read("grade", pin)
    source = prior.read("result", doc["reference"])
    truth = list(prior.rows(prior.read("print", source["source"]), print_pages.LABELS))
    original = list(prior.rows(prior.read("write", source["write"]), write.ROWS))
    pages = list(prior.rows(prior.read("read", source["read"]), read.DATA))
    new = list(s.rows(s.read("emit", doc["emit"]), emit.REPLIES))
    scores = list(s.rows(doc, grade.SCORES))
    pairs = []
    families = []
    totals = Counter()
    assert len(scores) == 338 and len(new) == len(original) == 1352
    for i, row in enumerate(scores):
        labels = []
        for m in range(4):
            y = truth[2 * i + m // 2]
            old = original[4 * i + m]
            x = new[4 * i + m]
            page = pages[2 * i + m // 2]
            assert y["group"] == row["family"] and row["lang"] == y["lang"]
            assert (
                old["j"] == x["j"] == m % 2 and x["photo"] == old["photo"] == y["photo"]
            )
            draw = m in (0, 3)
            a = []
            for k in ("read", "before", "change", "writer", "after"):
                if k in ("read", "before"):
                    rec = x["arms"][k]
                    exact, lit = test_hit(rec, page, y, draw)
                    totals["answered"] += int(rec["status"] == "answered")
                else:
                    out = old["arms"][k]
                    exact = int(check.hit(y, page, old, out))
                    lit = exact if draw else int(exact and out["text"] == y["answer"])
                assert [exact, lit] == row["hits"][m][k]
                a.append(exact)
                for tag in (row["lang"], "all"):
                    group = totals[tag, k] if (tag, k) in totals else Counter()
                    group["all"] += exact
                    group["drawing" if draw else "words"] += exact
                    group["literal"] += lit
                    totals[tag, k] = group
            labels.append(a)
        pairs.append(labels)
        families.append(row["family"])
        for k, col in zip(
            ("read", "before", "change", "writer", "after"),
            zip(*labels, strict=True),
            strict=True,
        ):
            for tag in (row["lang"], "all"):
                group = totals[tag, k]
                group["all4"] += int(all(col))
                group["both"] += int(all(col[:2])) + int(all(col[2:]))
    for tag, section in doc["sections"].items():
        for k, r in section["arms"].items():
            sel = totals[tag, k]
            assert sel["literal"] == r["literal"]["all"]
            assert all(
                sel[name] == r[name]
                for name in ("all4", "both", "drawing", "words", "all")
            )
    error, ok = verify(pairs, families, doc["comparisons"])
    accepted = ok and totals["answered"] == 2704
    assert doc["eligible"] == accepted
    s.finish(
        "check",
        t,
        b,
        grade=pin,
        pages=len(pages),
        scores=1352 * 5,
        intervals=12,
        error=error,
        eligible=accepted,
        answers=totals["answered"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
