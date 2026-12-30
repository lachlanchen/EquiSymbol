"""Separate audit from delivered actions to observed frequencies and paired intervals."""

from collections import defaultdict, Counter
from math import isclose
import re
import sys

import numpy as np

from research.reading_confirmation import grade as prior
from research.stream_exam_kit import load_rows
from . import grade, emit, reserve, seal, study as s
from .study import c

DIGITAL = ("typed", "ids", "glyphs")
VIEWS = ("sans", "serif")
ACTIONS = ("initial", "history", "displaced", "photographed")
INHERITED = ("installed", "reader", "qwen")


def locate(rects, size, layout):
    """Fill scan lines with the union. Use foreground weights of the source font."""
    hits = set()
    centers = set()
    occ = np.zeros(size[::-1], dtype=np.uint8)
    for x0, y0, x1, y1 in rects:
        assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]
        occ[y0:y1, x0:x1] = 1
    for j, cell in enumerate(layout):
        if not cell.visible:
            continue
        col, row = cell.center
        if occ[row, col]:
            centers.add(j)
        h, w = cell.ink.shape
        part = occ[cell.y : cell.y + h, cell.x : cell.x + w]
        if cell.ink[part != 0].sum() * 2 >= cell.ink.sum():
            hits.add(j)
    return hits, centers


def audit(doc, targets, entries, prior_row, grades, render):
    i = doc["ordinal"]
    assert (
        doc["id"] == targets["id"] == prior_row["id"]
        and doc["key"] == prior_row["key"] == targets["key"]
    )

    def take(net, mode, face, j):
        return grades.pop((net, mode, face, i, j))

    for name in INHERITED:
        for v in VIEWS:
            for j, observed in enumerate(prior_row["scores"][name + "-" + v]):
                row = take("prior", name, v, j)
                assert (
                    row["spelling"]
                    == observed["exact" if name == "qwen" else "spelling"]
                )
                if name != "qwen":
                    assert row["location"] == observed["exact"]
                    assert row["joint"] == observed["both_criteria"]
    surface = doc["passage"]
    ink = set(k for k, t in enumerate(surface) if not t.isspace())
    byview = {v: render[doc["key"][:2], v].print(surface) for v in VIEWS}
    ready = {}
    for a in entries:
        face, j, k = a["face"], a["slot"], a["mode"]
        assert k in (DIGITAL if face == "digital" else ACTIONS) and j in (0, 1)
        r = take(a["network"], k, face, j)
        for attr in ("failed", "available", "role"):
            assert r[attr] == a[attr]
        if not a["failed"]:
            assert r["p"] == a["probability"] and r["previous"] == a["previous"]
        ok = not a["failed"] and a["role"] != "declined" and a["text"] is not None
        assert r["available"] == ok
        pairs = targets["targets"][j]
        gold = [re.sub(r"\s+", "", surface[x:y]) for x, y in pairs]
        assert r["spelling"] == (ok and re.sub(r"\s+", "", a["text"]) in gold)
        if k == "displaced":
            assert "location" not in r
            continue
        left = right = False
        if a["role"] == "quote":
            if face == "digital":
                left = right = list(a["span"]) in pairs
            else:
                key = (face, tuple(tuple(t) for t in a["evidence"]))
                if key not in ready:
                    img, pos = byview[face]
                    ready[key] = locate(key[1], img.size, pos)
                truth = [{t for t in ink if x <= t < y} for x, y in pairs]
                assert all(truth)
                left, right = [covered in truth for covered in ready[key]]
        assert r["location"] == left and r["center"] == right
        assert r["joint"] == (left and r["spelling"])


def check_counts(table, values):
    # Keys are (document,face,question). Digital inputs have a single observation.
    n = len(values)
    assert table["articles"] == n
    assert table["both"] == sum(sum(x) == 4 for x in values)
    assert table["per_question"] == sum((a and c) + (b and d) for a, b, c, d in values)
    for j, v in enumerate(VIEWS):
        cols = [row[2 * j : 2 * j + 2] for row in values]
        assert table["per_view"][v] == sum(map(sum, cols))
        assert table["paired"][v] == sum(map(all, cols))


def paired(effect, our, other, frequencies):
    complete = [int(all(x)) - int(all(y)) for x, y in zip(our, other, strict=True)]
    delta = [
        int(u) - int(v)
        for x, y in zip(our, other, strict=True)
        for u, v in zip(x, y, strict=True)
    ]
    assert (effect["gains"], effect["losses"]) == (delta.count(1), delta.count(-1))
    assert (effect["gain_docs"], effect["loss_docs"]) == (
        complete.count(1),
        complete.count(-1),
    )
    per_pair = [sum(delta[i : i + 4]) / 4 for i in range(0, len(delta), 4)]
    for name, data in (("all", per_pair), ("both", complete)):
        assert len(data) == frequencies.shape[1]
        estimates = (frequencies @ np.array(data, np.float64)) / len(data)
        result = effect[name]
        assert isclose(result["value"], sum(data) / len(data), abs_tol=2e-14)
        assert np.allclose(
            np.quantile(estimates, (0.025, 0.975)), result["ci"], rtol=0, atol=2e-14
        )


def recount(result, docs, items, net):
    rng = np.random.default_rng(30270106)
    batches = {}
    for name in reserve.NAMES:
        ids = [i for i, d in enumerate(docs) if d["key"] == name]
        assert len(ids) == 64
        counts = [
            np.bincount(x, minlength=len(ids))
            for x in rng.integers(len(ids), size=(10000, len(ids)))
        ]
        batches[name] = (ids, np.array(counts, np.float64))
    intervals = 0
    grouped = defaultdict(dict)
    for r in items:
        if r["network"] not in ("prior", net):
            continue
        grouped[r["mode"]][r["i"], r["face"], r["j"]] = r
    names = (*ACTIONS, *DIGITAL, *INHERITED)
    assert set(grouped) == set(names)
    for group in (*reserve.NAMES, "en", "zh", "all"):
        buckets = [
            v for k, v in batches.items() if group == "all" or k.startswith(group)
        ]
        weights = np.concatenate([m for ids, m in buckets], axis=1)
        domain = [d for ids, m in buckets for d in ids]
        table = result["tables"][group]
        vectors = {}
        for name in names:
            v = grouped[name]
            real = ["digital"] if name in DIGITAL else list(VIEWS)
            grid = [
                [v[i, f, j] for f in (real * 2)[:2] for j in (0, 1)] for i in domain
            ]
            for metric, counts in table["totals"][name].items():
                vals = [[r[metric] for r in row] for row in grid]
                check_counts(counts, vals)
                if metric == "spelling":
                    vectors[name] = vals
            if name in INHERITED:
                continue
            raw = [v[i, f, j] for i in domain for f in real for j in (0, 1)]
            logged = table["usage"][name]
            assert (
                len(raw) == logged["calls"]
                and Counter(x["role"] for x in raw) == logged["actions"]
            )
            assert sum(bool(x.get("previous")) for x in raw) == logged["used_history"]
            for f in ("failed", "replied"):
                assert (
                    sum(x["available" if f == "replied" else f] for x in raw)
                    == logged[f]
                )
            live = [x for x in raw if not x["failed"]]
            bins = np.searchsorted(
                [0.5, 0.8, 0.95], [x["p"] for x in live], side="right"
            )
            for j, label in enumerate(("[0,.5)", "[.5,.8)", "[.8,.95)", "[.95,1]")):
                chosen = [live[t] for t in np.where(bins == j)[0]]
                binrow = logged["confidence"][label]
                assert (len(chosen), sum(x["spelling"] for x in chosen)) == (
                    binrow["n"],
                    binrow["correct"],
                )
                if chosen:
                    assert (
                        abs(np.mean([x["p"] for x in chosen]) - binrow["score"]) < 1e-12
                    )
                    assert (
                        abs(np.mean([x["spelling"] for x in chosen]) - binrow["rate"])
                        < 1e-12
                    )
                else:
                    assert binrow["rate"] is binrow["score"] is None
        assert set(table["contrast"]) == set(names) - {"initial"}
        for name, effect in table["contrast"].items():
            paired(effect, vectors["initial"], vectors[name], weights)
            intervals += 2
        if group in ("en", "zh"):
            lo = {k: v["both"]["ci"][0] for k, v in table["contrast"].items()}
            assert result["by_language"][group] == dict(
                ahead=min(lo[k] for k in (*INHERITED, "displaced")) > 0,
                separate=lo["history"] > 0,
            )
    used = ("en",) if net == "english" else ("en", "zh")
    for k in ("ahead", "separate"):
        assert result[k] == all(result["by_language"][lang][k] for lang in used)
    return intervals


def main(pin):
    t, b = s.begin("check", *grade.FILES, s.R / "check.py", s.path("result"))
    result = s.read("result", pin)
    frozen = s.read("seal", result["seal"])
    docs = reserve.sources(s.read("source", frozen["source"]))
    rows = list(s.rows(result, grade.RESULTS))
    live = list(s.rows(frozen, seal.ROWS))
    nets = set(frozen["runs"])
    assert len(rows) == 256 * (22 * len(nets) + 12)
    assert (
        set(result["arms"]) == nets
        and len(live) == result["answers"] == frozen["answers"]
    )
    targets = c.read(prior.r.Y, c.read(prior.r.OUT)["targets"])
    originals = list(load_rows(prior.LEDGER, c.read(prior.OUT, s.EARLIER)["ledger"]))
    labels = {t["id"]: t for t in targets}
    assert len(labels) == len(targets) == 288
    targets = [labels[x["id"]] for x in originals]
    assert len(targets) == len({x["id"] for x in targets}) == 256
    indexed = {(r["network"], r["mode"], r["face"], r["i"], r["j"]): r for r in rows}
    assert len(indexed) == len(rows)
    groups = defaultdict(list)
    for e in live:
        groups[e["i"]].append(e)
    fonts = emit.font_bank()
    for i, (doc, y, old) in enumerate(zip(docs, targets, originals, strict=True)):
        assert doc["ordinal"] == i and len(groups[i]) == 22 * len(nets)
        audit(doc, y, groups[i], old, indexed, fonts)
    assert not indexed
    intervals = {
        net: recount(result["arms"][net], docs, rows, net) for net in sorted(nets)
    }
    assert all(k == 126 for k in intervals.values())
    assert result["transport"] == frozen["transport"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        calls=len(live),
        scores=len(rows),
        intervals=intervals,
        documents=len(docs),
        transport=result["transport"],
        decisions={
            net: {
                k: result["arms"][net][k] for k in ("ahead", "separate", "by_language")
            }
            for net in sorted(nets)
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
