"""Independent publisher, pixel, union-area, location, cost and interval checks."""

from collections import defaultdict, Counter
import sys
from zipfile import ZipFile
import numpy as np

from research.glyph_measure import check as old
from research.press_test import cmrc, review
from . import study as s
from .study import c, g
from .write import w


def integral(mask):
    data = (
        np.pad(mask, ((1, 0), (1, 0)))
        .cumsum(axis=0, dtype=np.int32)
        .cumsum(axis=1, dtype=np.int32)
    )

    def region(x, y, r, b):
        return (
            int(data[y, x] + data[b, r] - data[y, r] - data[b, x])
            if x < r and y < b
            else 0
        )

    return region


class Observed:
    def __init__(self, paper, passage, layout, sites):
        h, w = paper.shape[:2]
        rgb = paper[:, :, :3].astype(np.int32)
        # PIL's integer conversion is checked against decoded displays on replay.
        grey = (rgb @ np.array([19595, 38470, 7471], np.int32) + 32768) >> 16
        self.total = integral(grey < 168)
        self.targets = []
        x = np.arange(w) + 0.5
        y = np.arange(h) + 0.5
        for begin, end in sites:
            cells = []
            for i in range(begin, end):
                if passage[i].isspace():
                    continue
                u, v, r, b = layout[i]
                left, right = np.searchsorted(x, [u, r])
                top, bottom = np.searchsorted(y, [v, b])
                cells.append((left, top, right, bottom))
            self.targets.append((cells, sum(self.total(*c) for c in cells)))

    def check(self, boxes, record):
        # The camera partitions strips. Never assume a pixel is counted once.
        area = 0
        sent = 0
        for i, (a, b, d, e) in enumerate(boxes):
            area += (d - a) * (e - b)
            sent += self.total(a, b, d, e)
            for x, y, r, t in boxes[:i]:
                assert d <= x or r <= a or e <= y or t <= b
        assert (area, sent) == (record["area"], record["sent"])
        valid = False
        assert len(self.targets) == len(record["ink"])
        for (cells, target), pair in zip(self.targets, record["ink"], strict=True):
            overlap = sum(
                self.total(max(x, u), max(y, v), min(r, q), min(b, z))
                for x, y, r, b in boxes
                for u, v, q, z in cells
                if x < q and u < r and y < z and v < b
            )
            assert (overlap, target) == tuple(pair)
            valid |= bool(
                overlap and overlap / sent >= 0.98 and overlap / target >= 0.98
            )
        assert int(valid) == record["faithful"]


def verify_table(name, panel, items, doc, seal):
    n = panel["n"]
    boot = np.random.default_rng(30261231)
    wts = np.stack(
        [np.bincount(boot.integers(n, size=n), minlength=n) for _ in range(10000)]
    )
    stats = {}
    for arm in s.ALL:
        for form in s.FORMS:
            rows = items[name, arm, form]
            assert len(rows) == 2 * n
            fields = panel["results"][arm + "/" + form]
            for k, v in fields.items():
                if k.endswith("_pairs"):
                    votes = np.array([x[k[:-6]] for x in rows])
                    a = votes[::2] * votes[1::2]
                    assert int(a.sum()) == v
                    stats[arm, form, k[:-6]] = a
                elif k == "median":
                    assert np.isclose(
                        v, np.quantile([x["frame"] + x["seconds"] for x in rows], 0.5)
                    )
                elif k == "seconds":
                    assert abs(v - sum(x["frame"] + x["seconds"] for x in rows)) < 1e-8
                elif k == "hit_area":
                    assert v == sum(x["area"] * x["faithful"] for x in rows)
                elif k == "f1":
                    assert abs(v - np.mean([x["ordered"] for x in rows])) < 1e-12
                else:
                    assert v == sum(x[k] for x in rows)
        for key in ("hit", "support", "faithful"):
            stats[arm, "four", key] = stats[arm, "jpeg", key] * stats[arm, "serif", key]
    for method in ("flow", "crop", "frame"):
        for form in (*s.FORMS, "four"):
            for key in ("hit", "support", "faithful"):
                stats[method, form, key] = (
                    sum(stats[method + i, form, key] for i in ("1", "2")) / 2
                )
    assert {"/".join(k): float(v.sum()) for k, v in stats.items()} == panel["counts"]
    assert len(panel["paired"]) == 18
    for k, entry in panel["paired"].items():
        between, measure = k.split("/")
        a, b = between.split("-")
        diff = stats[a, "four", measure] - stats[b, "four", measure]
        assert np.mean(diff) == entry["estimate"]
        assert (
            int(np.sum(diff > 0)) == entry["gain"]
            and int(np.sum(diff < 0)) == entry["loss"]
        )
        assert np.allclose(
            np.percentile((wts @ diff) / n, [2.5, 97.5]),
            entry["interval"],
            rtol=0,
            atol=1e-13,
        )
    if name != "next":
        return
    options = []
    for k in ("frame", "crop"):
        tests = doc["decision"]["tests"][k]
        ok = (
            seal["verified"]
            and seal["calls"] == seal["completed"] == seal["grids"] * 40
        )
        ok &= stats[k + "1", "four", "hit"].sum() * 3 >= n
        ok &= (
            stats[k + "1", "book", "hit"].sum() + 2
            >= stats["original", "book", "hit"].sum()
        )
        for c0 in ("original", "older", "flow"):
            for metric in ("hit", "faithful"):
                if c0 != "flow" or metric == "hit":
                    ok &= (
                        panel["paired"][k + "-" + c0 + "/" + metric]["interval"][0] > 0
                    )
        if k == "frame":
            ok &= all(
                d[k + j]["same"] == 2 * doc["panels"][p]["n"]
                for p, d in seal["borders"].items()
                for j in "12"
            )
        else:
            ok &= seal["calls"] == 4 * seal["identical_proposals"]
        assert bool(ok) == tests["qualified"] == all(tests["tests"].values())
        if ok:
            options.append(k + "1")
    assert doc["decision"]["eligible"] == next(iter(options), None)


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        g.R / "check.py",
        s.base.R / "review.py",
        s.path("result"),
        s.path("seal"),
        s.path("write"),
    )
    doc = s.read("result", pin)
    lock = s.read("seal", doc["seal"])
    out = s.read("write", lock["write"])
    assert out["files"] == lock["files"]
    data = s.read("reservation", lock["reservation"])
    olddata = g.read("reservation", s.RESERVE)
    gold = g.rows(olddata, g.GOLD) + list(s.rows(data, g.GOLD))
    with cmrc.edition() as prod:
        file = c.check(prod.DEV, prod.CHECKS[prod.DEV])
        b.update(c.pins([file]))
        pages = {r["id"]: r for z in c.read(file)["data"] for r in z["paragraphs"]}
    trace = s.rows(out, w.LEDGER)
    grades = s.rows(doc, "observations.gz")
    batches = defaultdict(list)
    n = Counter()
    failures = Counter()
    with ZipFile(s.asset(out, w.PACK)) as archive, s.photos(data) as picture:
        for i, (item, goldrow) in enumerate(
            zip(s.rows(data, g.SOURCE), gold, strict=True)
        ):
            real = pages[item["id"]]
            passage = real["context"]
            assert goldrow["id"] == item["id"] and goldrow["passage"] == passage
            for q, u in zip(item["questions"], goldrow["questions"], strict=True):
                question = next(row for row in real["qas"] if row["id"] == q["id"])
                assert question["question"] == q["q"] == u["q"]
                assert set(u["strings"]) == {
                    s.base.normalize(x["text"]) for x in question["answers"]
                } - {""}
                for begin, end in u["sites"]:
                    assert s.base.normalize(passage[begin:end]) in u["strings"]
                for form in s.FORMS:
                    area = goldrow["areas"]
                    layout = (
                        area[form]
                        if form != "border"
                        else [
                            [a + 39, t + 23, r + 39, b + 23]
                            for a, t, r, b in area["jpeg"]
                        ]
                    )
                    raw = picture(item, form)
                    page = old.rgba(raw)
                    index = review.Page(layout)
                    chart = Observed(page, passage, layout, u["sites"])
                    calls = {}
                    for _ in s.ALL:
                        v = next(trace)
                        calls[v["arm"]] = v
                    for name in s.ALL:
                        v = calls[name]
                        x = next(grades)
                        assert x["arm"] == name and x["form"] == v["form"] == form
                        assert v["prompt"] == c.digest(q["q"]) and v[
                            "media"
                        ] == c.digest(raw)
                        assert v["files"] == x["response"]
                        assert (
                            v["i"] == x["i"] == i
                            and x["prompt"] == v["question"] == q["id"]
                        )
                        n["marks"] += old.pixels(archive, page, v)
                        old.answer(passage, layout, question, index, v, x)
                        chart.check(v["boxes"], x)
                        n["responses"] += 1
                        batches[item["panel"], name, form].append(x)
                        if name == "flow1":
                            for j, box in enumerate(v["source"]):
                                if index(box) == -1:
                                    failures[item["panel"], form, "miss"] += 1
                                    if (
                                        j + 1 == len(v["source"])
                                        or v["source"][j + 1][1] != box[1]
                                    ):
                                        failures[item["panel"], form, "last"] += 1
            if i % 16 == 15:
                print(i + 1, n["responses"], flush=True)
    assert next(trace, None) is None and next(grades, None) is None
    assert (
        n["responses"] == doc["rows"] == lock["calls"] and n["marks"] == lock["marks"]
    )
    for key, panel in doc["panels"].items():
        verify_table(key, panel, batches, doc, lock)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        paired_intervals=18 * 3,
        eligible=doc["decision"]["eligible"],
        verified=True,
        original_unmatched={"/".join(k): v for k, v in failures.items()},
        **n,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
