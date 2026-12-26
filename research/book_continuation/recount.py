"""Reopen each EPUB, both pages and every returned glyph. Audit all decisions."""

from collections import Counter
import sys
import numpy as np
from . import books, study as s, grade
from .study import c


def replay(panel, texts):
    rows, log, check = books.choose()
    assert texts == rows and panel["overlap"] == check and panel["selection"] == log
    info, images = books.material(rows)
    for k in info:
        assert c.orjson.loads(c.orjson.dumps(info[k])) == panel[k]
    for name, data in images.items():
        assert (books.PAGES / (name + ".png")).read_bytes() == data and c.digest(
            data
        ) == name
    assert [x["title"] for x in rows] == sorted(
        {x["title"] for x in rows}, key=lambda x: c.digest("book-page|" + x)
    )
    return len(images)


def count(scores, lines, texts, items, votes, pilot, ledger):
    n = len(texts)
    assert len(lines) == scores["questions"] == 4 * (2 * n + 1)
    by = {(r["work"], r["arm"], r["view"]): r for r in ledger}
    assert len(by) == len(ledger) == len(items) == 10 * n
    sources = {(r["work"], r["arm"], r["view"]): r for r in lines}
    hits = Counter()
    for item in items:
        k, a, v = item["work"], item["arm"], item["view"]
        result = by[k, a, v]
        assert all(item[key] == result[key] for key in item)
        vote = votes[item["card"]]["grade"]
        whole = vote == "coherent"
        assert result["coherent"] == whole and result["grade"] == vote
        if v == "control":
            hits[a] += int(whole)
            continue
        row = sources[k, a, v]
        assert item["visible"] == row["visible"]
        stop = row["stop"]
        natural = stop in ("stop", "close")
        assert natural or (stop == "cap" and row["steps"] == 640)
        ok = row["clear"] and natural and row["size"] < 641
        label = texts[k]["successor"]
        assert result["complete"] == (whole and ok)
        assert result["literal"] == (ok and row["answer"] == label)
        assert result["opening"] == (row["answer"] or "").startswith(label[:8])
        assert (
            result["stopped"] == natural
            and result["within"] == (row["size"] < 641)
            and result["clear"] == row["clear"]
        )
    assert dict(hits) == scores["controls"]
    calibrated = hits["genuine"] >= -(-3 * n // 4) and hits["donor"] <= n // 4
    res = np.random.Generator(np.random.PCG64(1200728)).choice(n, (10000, n))
    counts = np.array([np.bincount(x, minlength=n) for x in res])

    def match(key, a, b):
        d = np.asarray(a, dtype=np.int16) - b
        r = scores["intervals"][key]
        assert r["gains"] == (d > 0).sum() and r["losses"] == (d < 0).sum()
        actual = np.r_[sum(d) / n, np.percentile(counts @ d / n, [2.5, 97.5])]
        np.testing.assert_allclose(
            actual, [r["mean"], r["lower"], r["upper"]], atol=1e-15, rtol=0
        )

    found = {}
    for arm in s.ARMS:
        stats = scores["by_reader"][arm]
        for name in s.FACES:
            group = [by[j, arm, name] for j in range(n)]
            for key, num in stats[name].items():
                if key == "grades":
                    assert Counter(q["grade"] for q in group) == num
                else:
                    assert sum(x[key] for x in group) == num
            found[arm, name] = np.array([x["complete"] for x in group], dtype=np.int16)
        found[arm, "both"] = found[arm, "serif"] * found[arm, "kai"]
        assert stats["same_display"] == sum(
            len({by[j, arm, f]["visible"] for f in s.FACES}) == 1 for j in range(n)
        )
        blank = sources[-1, arm, "blank"]
        assert stats["blank"] == {
            k: blank[k] for k in ("steps", "stop", "clear", "size")
        }
        match(arm + "/kai-serif", found[arm, "kai"], found[arm, "serif"])
        if arm != "original":
            for f in ("serif", "kai", "both"):
                match(arm + "-original/" + f, found[arm, f], found["original", f])
        b = int(found[arm, "both"].sum())
        assert stats["both"] == b
        threshold = b >= -(-n // 3)
        assert scores["decision"][arm] == dict(
            enough=n >= 12,
            calibrated=calibrated,
            one_third=threshold,
            prior_continuation=pilot[arm]["criteria"]["long"],
            prior_pass=pilot[arm]["passed"],
            replicates=threshold and n >= 12 and calibrated and pilot[arm]["passed"],
        )


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    _, panel, lines, texts, items, votes, previous = grade.load(result["review"], True)
    ledger = list(c.consume(grade.GRADE, result["private"]))
    size = replay(panel, texts)
    count(result, lines, texts, items, votes, previous, ledger)
    b = result["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        books=len(texts),
        images=size,
        episodes=len(lines),
        intervals=len(result["intervals"]),
        judgments=len(votes),
        logical_ratings=len(items),
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
