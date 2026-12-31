"""Only after all predictions have closed, join the first question and original annotations."""

from collections import Counter
import sys
import numpy as np
from research.reading_switch import grade as old
from research.observed_pages import result as other
from . import study as s, seal
from .study import c

ARMS = ("native", "general", "switch", "exchanged", "reversed")
DIFF = ("native", "general", "exchanged")


def closure(pin):
    score = s.read("seal", pin)
    job, rows, raw, by = seal.inputs(score["run"])
    c.check(s.WORK / s.MARKS, job["streams"])
    assert score["returns"] == len(by) and score["units"] == len(rows)
    media = s.read("media", score["media"])
    screen = s.read("screen", media["clean"])
    roster = s.read("roster", screen["source"])
    return roster, rows, by


def labels(roster, rows):
    photos = [r for r in rows if not r["screen"]]
    answers = other.references(photos)
    assert len(photos) == len(answers)
    first = {}
    for x, y in zip(
        c.consume(s.WORK / s.WORDS, roster["questions"]),
        c.consume(s.WORK / s.REFERENCES, roster["targets"]),
        strict=True,
    ):
        assert x["id"] == y["id"] and len(y["targets"]) == 2
        first[x["id"]] = [x["passage"][left:right] for left, right in y["targets"][0]]
        assert first[x["id"]]
    return [first[r["id"]] if r["screen"] else answers[r["id"]] for r in rows]


def score(rows, by, refs):
    table = []
    for i, (r, y) in enumerate(zip(rows, refs, strict=True)):
        arms = {}
        for k in ARMS:
            key = (
                (i, k, "switch")
                if k in ("exchanged", "reversed")
                else (i, "original", k)
            )
            if key not in by:
                assert (k == "reversed" and not r["screen"]) or (
                    k == "exchanged" and s.donor(rows, i) is None
                )
                continue
            x = by[key]
            ans = x["reply"]["answer"]
            arms[k] = dict(
                old.credit(x, y),
                decision=x["decision"],
                returned=None if not ans else ans["sha"],
            )
        table.append(
            dict(
                group=r["group"],
                index=i,
                screen=r["screen"],
                dark=r.get("dark_ink"),
                arms=arms,
            )
        )
    return table


def count(rows):
    all_stats = {}
    pairs = {}
    for name in ARMS:
        a = [x["arms"][name] for x in rows if name in x["arms"]]
        if not a:
            continue
        all_stats[name] = dict(
            n=len(a),
            stops=Counter(x["stop"] for x in a),
            exact=sum(x["exact"] for x in a),
            native=sum(x["native"] for x in a),
            available=sum(x["available"] for x in a),
            seconds=sum(x["ns"] for x in a) / 1e9,
        )
        if name == "switch":
            continue
        cells = Counter(
            str(x["arms"]["switch"]["exact"]) + str(x["arms"][name]["exact"])
            for x in rows
            if name in x["arms"]
        )
        pairs[name] = {k: cells[k] for k in ("00", "01", "10", "11")}
    double = [r["arms"] for r in rows if "reversed" in r["arms"]]
    polarity = {}
    if double:
        polarity = {"n": len(double)}
        for key in ("decision", "native", "returned"):
            polarity[key] = sum(a["switch"][key] == a["reversed"][key] for a in double)
        for dark, k in ((True, "dark_ink"), (False, "light_ink")):
            items = [
                r["arms"]["switch" if r["dark"] == dark else "reversed"]
                for r in rows
                if r["screen"]
            ]
            polarity[k] = sum(v["exact"] for v in items)
    return dict(n=len(rows), arms=all_stats, transitions=pairs, polarity=polarity)


def intervals(rows):
    """Each collection stays at its original weight. One draw per document."""
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    values = np.zeros((10000, len(DIFF)), dtype=np.int64)
    n = np.zeros(len(DIFF), dtype=np.int64)
    point = n.copy()
    for key in sorted({r["group"] for r in rows}):
        members = [r["arms"] for r in rows if r["group"] == key]
        assert all(("exchanged" in a) == (len(members) > 1) for a in members)
        idx = rng.integers(len(members), size=(len(values), len(members)))
        for j, name in enumerate(DIFF):
            margins = np.array(
                [a["switch"]["exact"] - a[name]["exact"] for a in members if name in a]
            )
            if margins.size:
                values[:, j] += margins[idx].sum(1)
                n[j] += len(margins)
                point[j] += margins.sum()
    return {
        k: dict(
            n=int(n[j]),
            estimate=float(point[j] / n[j]),
            limits=np.quantile(values[:, j] / n[j], [0.025, 0.975]).tolist(),
        )
        for j, k in enumerate(DIFF)
        if n[j]
    }


def main(pin):
    t, b = s.next_stage(
        "result",
        "seal",
        pin,
        s.ROOT / "grade.py",
        s.ROOT / "seal.py",
        "research/reading_switch/grade.py",
        "research/observed_pages/result.py",
    )
    roster, rows, by = closure(pin)
    references = labels(roster, rows)
    table = score(rows, by, references)
    check = s.read("seal", pin)
    groups = {
        k: count([r for r in table if r["group"] == k])
        for k in sorted({r["group"] for r in table})
    }
    screens = [r for r in table if r["screen"]]
    en = [r for r in screens if r["group"].startswith("en-")]
    zh = [r for r in screens if r["group"].startswith("zh-")]
    docs = [r for r in table if not r["screen"]]
    totals = count(table)
    ci = intervals(table)
    criteria = dict(
        english=len(en) >= 96,
        pictures=len(docs) >= 96,
        served=4 * totals["arms"]["switch"]["native"] >= len(table),
        **{k: k in ci and ci[k]["limits"][0] > 0 for k in DIFF},
    )
    s.end(
        "result",
        t,
        b,
        seal=pin,
        grade=c.rows(s.WORK / s.GRADE, table),
        by_collection=groups,
        criteria=criteria,
        groups=dict(english=count(en), chinese=count(zh), pictures=count(docs)),
        transfer=all(criteria.values()),
        total=totals,
        paired=ci,
        parity=check["differences"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
