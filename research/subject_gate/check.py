"""Independently compare complete printed series and reconstruct the paired contrasts."""

from collections import Counter
from itertools import chain
import sys
import numpy as np
from research.book_history import directory, score
from . import emit, grade, review, questions, study as s
from .study import h, c


def covers(expected, box):
    x, y, u, v = expected
    i, j, a, b = box
    common = max(0, min(u, a) - max(x, i)) * max(0, min(v, b) - max(y, j))
    area = (a - i) * (b - j) + (u - x) * (v - y)
    return common > 0 and 3 * common >= area


def verify(rows, signed):
    led = dict.fromkeys(s.ARMS)
    keys = sorted({(r["book"], r["group"]) for r in rows if r["kind"] != "glyph"})
    assert all(sum(x[0] == vol for x in keys) >= 8 for vol in h.BOOKS)
    for label, numbers in signed["requests"].items():

        def admit(r):
            if r["kind"] != "direct":
                return label == r["kind"]
            return label in [
                "direct",
                r["language"],
                "appeared" if r["appeared"] else "unseen",
            ]

        sub = list(filter(admit, rows))
        assert len(sub) == numbers["n"]
        for a in s.ARMS:
            seen = Counter()
            for r in sub:
                seen.update(r["grades"][a])
                seen.update(pair_calls=int(r["second"][a]))
            assert numbers[a] == {k: seen[k] for k in (*grade.FIELDS, "pair_calls")}
    for arm in s.ARMS:
        failures = set(
            (r["book"], r["group"], r["language"], r["kind"])
            for r in rows
            if not r["grades"][arm]["complete"] and r["kind"] != "glyph"
        )
        values = np.array(
            [
                [
                    (book, i, lang, q) not in failures
                    for lang in ("en", "zh")
                    for q in ("direct", "pair")
                ]
                for book, i in keys
            ],
            dtype=int,
        )
        led[arm] = values
        g = signed["groups"][arm]
        assert [g["single"], g["pair"], g["total"], g["all_four"]] == [
            values[:, ::2].sum(),
            values[:, 1::2].sum(),
            values.sum(),
            (values.sum(1) == 4).sum(),
        ]
    n = sum(x[0] == h.BOOKS[0] for x in keys)
    rng = np.random.default_rng(s.SEED)
    sample = np.hstack(
        [
            rng.integers(0, n, (10000, n)),
            rng.integers(n, len(keys), (10000, len(keys) - n)),
        ]
    )
    for method, value in signed["changes"].items():
        x = led["visual"] - led[method]
        assert (
            np.sum(x > 0) == value["gain"]
            and np.sum(x < 0) == value["loss"]
            and x.mean() == value["delta"]
        )
        statistic = x.sum(1)[sample].sum(1) / (len(keys) * 4)
        np.testing.assert_allclose(
            np.percentile(statistic, [2.5, 97.5]), value["interval"], atol=1e-15, rtol=0
        )
    assert signed["lost_isolated"] == len(
        [
            1
            for r in rows
            if r["kind"] == "glyph"
            and r["grades"]["single"]["complete"]
            and not r["grades"]["visual"]["complete"]
        ]
    )
    assert signed["groups"]["n"] == len(keys)


def main(pin):
    t, b = s.start(
        "verification",
        s.path("result"),
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        h.path("review"),
        h.path("directory"),
        h.R / "score.py",
        h.S / "plate_index.py",
    )
    result = s.read("result", pin)
    f = s.read("freeze", result["freeze"])
    p = s.read("panel", f["panel"])
    assert f["verified"] and f["repeated_pointers"] == 1920
    new = list(c.consume(review.TARGETS, p["targets"]))
    old, before = score.references(s.OLD["review"])
    expected = chain(questions.prompts(new, h.BOOKS), before)
    rows = list(c.consume(grade.GRADES, result["grades"]))
    _, index = directory.get(s.OLD["directory"])
    totals = Counter()
    for i, (r, q, a) in enumerate(
        zip(rows, expected, c.consume(emit.FILES, f["ledger"]), strict=True)
    ):
        recent = i < p["fresh"]
        pool = new if recent else old
        label = pool[q["target"]]
        pair_no = [
            j["ordinal"] for j in pool if j["book"] == label["book"] and j["eligible"]
        ].index(q["target"]) // 2
        assert (
            pair_no == r["group"]
            and r["subject"] == q["target"]
            and r["book"] == q["edition"] == label["book"]
        )
        assert r["language"] == q["language"] and r["face"] == q["print"]
        assert r["kind"] == ("glyph" if q["language"] == "glyph" else q["kind"])
        assert r["panel"] == a["panel"] == ("new" if recent else "retained")
        assert r["i"] == a["ordinal"] == (i if recent else i - p["fresh"])
        for arm in s.ARMS:
            chosen = (
                arm == "pair"
                or (arm == "visual" and a["score"] > 0)
                or (arm == "count" and a["count"]["positive"])
            )
            assert chosen == r["second"][arm]
            call = a["calls"]["pair" if chosen else "single"]
            word = call["question"]["nominated"]
            proposal = call["match"]["answer"]
            match = call["packet"] == label["book"] + "/" + str(label["page"])
            full = False
            if match:
                boxes = index.by_id[proposal["edition"], proposal["page"]]["record"][
                    "items"
                ]
                full = len(boxes) == len(label["boxes"]) and all(
                    covers(truth, v["box"]) for truth, v in zip(label["boxes"], boxes)
                )
            assert r["grades"][arm] == dict(
                issued=bool(call["packet"]),
                pointer=word == label["head"],
                page=match,
                complete=full,
            )
            totals[r["panel"]] += 1
    eligible = True
    for k, table in result["panels"].items():
        verify([r for r in rows if r["panel"] == k], table)
        g = table["groups"]
        v = table["requests"]["direct"]
        eligible &= (
            v["visual"]["complete"] + int(0.03 * v["n"]) >= v["single"]["complete"]
        )
        eligible &= g["visual"]["pair"] + int(0.05 * g["n"] * 2) >= g["pair"]["pair"]
        eligible &= not table["lost_isolated"]
        if k == "new":
            d = table["changes"]
            eligible &= (
                2 * v["visual"]["complete"] >= v["n"] and d["count"]["delta"] >= 0
            )
            eligible &= min(d[a]["interval"][0] for a in ("single", "pair")) > 0
        else:
            assert (
                v["single"]["complete"],
                g["single"]["pair"],
                v["pair"]["complete"],
                g["pair"]["pair"],
            ) == (276, 10, 246, 57)
    assert result["decision"]["selected"] == ("visual" if eligible else "single")
    assert totals == dict(new=4 * p["fresh"], retained=4 * p["earlier"])
    s.end(
        "verification",
        t,
        b,
        result=pin,
        decision=result["decision"],
        verified=True,
        grades=dict(totals),
        intervals=6,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
