"""Independent joins with exact dyadic overlaps and an integer IoU cutoff."""

from fractions import Fraction as F
from collections import Counter
from math import isfinite
import sys
import unicodedata
import numpy as np
from research.book_history import directory as d
from . import study as t, grade, seal, questions, write
from .study import c

STAGE = "check"


def text(x):
    word = unicodedata.normalize("NFKC", x).casefold()
    return "".join(
        s for s in word if unicodedata.category(s)[0] != "P" and not s.isspace()
    )


def enough(a, b):
    def area(x):
        return (x[2] - x[0]) * (x[3] - x[1])

    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    # 2*intersection >= union
    return w > 0 and h > 0 and w * h * 3 >= area(a) + area(b)


def recount(row, s, truth, k):
    p = row["addresses"][k]
    page = row["actual"].get(str(p))
    right = p == s["page"]
    plate = page and page["plate"]
    if right:
        assert (row["key"], s["png"]) == (s["id"], truth["png"])
    stages = series = False
    if right and plate:
        drawings = plate["source"]["items"]
        series = len(drawings) == len(truth["boxes"]) and all(
            enough(a["box"], b) for a, b in zip(drawings, truth["boxes"])
        )
        stages = series and [a["label"] for a in drawings] == truth["labels"]
    values = dict(returned=page is not None, page=right, series=series, stages=stages)
    if k == "named":
        return values
    natural = fact = False
    if page:
        a = page["written"]["answer"]
        natural = a["stop"] in ("close", "stop") and bool(a["valid"])
        fact = natural and any(
            text(g) == text(a["text"] or "") for g in truth["answers"]
        )
    return dict(
        **values,
        natural=natural,
        fact=fact,
        page_fact=fact and right,
        joint=series and fact,
        strict=stages and fact,
    )


def rebuild(row, entries, labels, matrix):
    q = {k: F(x) for k, x in row["proposal"]["weights"].items()}
    L = len(labels)
    weights = list(q.items())
    total = sum(q.values())
    rows = []
    for i, page, z in entries:
        a = z["probability"]
        lower = sum(f * F(a[k]) for k, f in weights if k in a)
        upper = lower + F(z["ceiling"]) * sum(f for k, f in weights if k not in a)
        real = sum(
            f * F(float(matrix[i, 0, labels[k]])) for k, f in weights if k in labels
        )
        assert lower <= real <= upper
        rows.append((page, lower, upper, real))
    header = max(rows, key=lambda item: item[1])
    first = (
        header[0]
        if max(q.values(), default=0) > F(1, 2)
        and header[1] * L > total
        and all(b < header[1] for p, _, b, _ in rows if p != header[0])
        else None
    )
    assert (row["selection"]["answer"] or {}).get("page") == first
    if "prose" not in row:
        return Counter(heading=len(entries))
    assert row["heading"] == first and row["labels"] == L
    metric = row["prose"]
    dot = row["dense"]
    assert len(dot) == len(metric) and all(map(isfinite, dot + metric))
    assert 1 + dot.index(max(dot)) == row["pictured"]
    assert row["context"] == max(rows, key=lambda z: metric[z[0] - 1])[0]
    kept = Counter(heading=len(entries))
    order = sorted((metric[p - 1] for p, *_ in rows), reverse=True)
    scale = int(row["common"])
    lower = []
    for (page, a, b, real), (lo, hi, rank, n) in zip(rows, row["rows"], strict=True):
        assert n == page and rank == 1 + order.index(metric[n - 1])
        assert F(int(lo), scale) == 1 + L * a and F(int(hi), scale) == 1 + L * b
        lower.append(
            (page, (1 + L * a) / rank, (1 + L * b) / rank, (1 + L * real) / rank)
        )
    chosen = max(lower, key=lambda item: item[1])
    unique = all(chosen[1] > r[2] for r in lower if r[0] != chosen[0])
    assert row["joint"] == (chosen[0] if unique else None)
    if unique:
        assert all(chosen[3] > r[3] for r in lower if r[0] != chosen[0])
    kept.update(bounds=len(rows), unique=int(unique), abstained=int(not unique))
    return kept


def intervals(data, outcome):
    # Two independent sets of draws in the stored volume order. Represent each
    # replicate by a vector of multiplicities and form a matrix product.
    rng = np.random.default_rng(512188)
    a = rng.choice(24, (10000, 24), replace=True)
    b = rng.choice(24, (10000, 24), replace=True)
    seen = np.zeros((10000, 48), dtype=np.int32)
    ix = np.arange(10000)[:, None]
    np.add.at(seen, (ix, a), 1)
    np.add.at(seen, (ix, b + 24), 1)
    checked = 0
    for suite in outcome.values():
        for name, x in suite.items():
            key = (x["first"], x["other"])
            differences = np.asarray(
                [int(r[key[0]][name]) - int(r[key[1]][name]) for r in data]
            )
            assert x["gain"] == int(sum(differences == 1)) and x["loss"] == int(
                sum(differences == -1)
            )
            assert x["effect"] == sum(differences) / 48
            low, high = np.quantile(seen @ differences, [0.025, 0.975]) / 48
            assert np.allclose(x["ci"], [low, high], atol=1e-14, rtol=0)
            checked += 1
    assert checked == 31
    return checked


def main(pin):
    start, bind = t.begin(
        STAGE, t.R / "check.py", t.path(grade.STAGE), d.h.path("directory")
    )
    report = t.read(grade.STAGE, pin)
    closed = t.read(seal.STAGE, report["seal"])
    w = t.read(write.STAGE, closed["write"])
    rows, q, roster = seal.archive(w)
    refs = c.read(t.file(q, "review.json"), questions.KEY)
    summary, index = seal.catalog(w)
    mat = np.load(d.h.file(summary, d.SCORES), mmap_mode="r", allow_pickle=False)
    labels = {n: i for i, n in enumerate(index.names)}
    assert mat.shape == (len(index.layers["all"].pages), 2, len(labels))
    groups = {k: [] for k in report["cohorts"]}
    tally = Counter()
    data = []
    scores = t.rows(report, grade.SCORES)
    for row, r, s, previous in zip(rows, refs, roster, scores, strict=True):
        assert previous["ordinal"] == r["ordinal"] == row["i"] == len(data)
        k = s["book"]
        entries = [
            (i, n, index.by_id[k, n]["all"])
            for i, (e, n) in enumerate(index.layers["all"].pages)
            if e == k
        ]
        for x in [row["named"], *row["queries"].values()]:
            tally.update(rebuild(x, entries, labels, mat))
        grade_row = {}
        for method in t.PRETTY:
            events = recount(row, s, r, method)
            assert all(
                previous["routes"][method][lkey] == v for lkey, v in events.items()
            )
            if method in t.RANK:
                events["changed_page"] = row["queries"]["changed"][method] == s["page"]
                assert previous["changed"][method] == events["changed_page"]
            grade_row[method] = events
        for scope in ("all", k, s["language"]):
            groups[scope].append(grade_row)
        data.append(grade_row)
    assert len(data) == 48
    for scope, sub in groups.items():
        counts = report["cohorts"][scope]
        assert counts["n"] == len(sub)
        for m in t.PRETTY:
            assert counts["routes"][m] == {
                event: sum(y[m][event] for y in sub) for event in sub[0][m]
            }
    checked = intervals(data, report["contrasts"])
    majority = [m for m in t.ARMS if sum(y[m]["joint"] for y in data) > 24]
    ci = report["contrasts"]
    assert report["decision"] == dict(
        majority=majority,
        enable_joint="joint" in majority
        and min(ci[m]["joint"]["ci"][0] for m in ("heading", "context")) > 0,
        above_picture=ci["pictured"]["joint"]["ci"][0] > 0,
        given_uses_page=ci["reading"]["fact"]["ci"][0] > 0,
    )
    t.publish(
        STAGE,
        start,
        bind,
        result=pin,
        verified=True,
        physical=closed["totals"],
        question_views=144,
        checked=tally,
        intervals=checked,
        decision=report["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
