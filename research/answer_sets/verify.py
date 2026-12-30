"""Second calculation from delivered letters, original positions and full answer sets."""

from collections import defaultdict
import math
import numpy as np

from . import grade as g, pictures as p, seal, sources as src, study as s
from .study import c


def norm(v):
    return "".join(v.casefold().split()).strip(".,!。！？") if v is not None else None


def recompute(parts, refs):
    predicted = list(map(norm, parts or []))
    n = len(predicted)

    def row(y):
        correct = set(map(norm, y))
        k = len(correct)
        hit = sum(value in predicted for value in correct)
        if parts is None:
            return (False, 0.0, 0, k)
        return (k == n == hit, 2 * hit / (k + n) if k + n else 1.0, hit, k)

    match, f, hits, available = max(row(y) for y in refs)
    return dict(
        f1=f,
        exact=match,
        emitted=n,
        expected=available,
        matched=hits,
        refused=(parts is not None and n == 0),
        error=(parts is None),
        unreadable=predicted.count(None),
    )


def audit(item, page, answers, stat):
    for name in ("pooled", "address", "single"):
        keep = (
            None if item is None else [x for x in item if name == "pooled" or x[name]]
        )
        from_key = None if keep is None else [x["text"] for x in keep]
        from_page = (
            None
            if keep is None
            else ["".join(map(page.__getitem__, x["source"])) for x in keep]
        )
        a = recompute(from_key, answers)
        b = recompute(from_page, answers)
        assert stat[name] == dict(
            a,
            projected_exact=b["exact"],
            projected_f1=b["f1"],
            projection_miss=a["exact"] and not b["exact"],
            reading_miss=not a["exact"] and b["exact"],
        )


def check_scores(doc, d, cfg, pages):
    cases = list(s.rows(doc, g.LEDGER))
    ref = list(s.rows(cfg, src.REF))
    old = g.controls()
    lookup = {}
    rows = 0
    for x, r, y in zip(pages, ref, cases, strict=True):
        i = x["id"]
        assert i == r["id"] == y["id"] and i not in lookup
        assert y["group"] == c.digest("".join(x["passage"].casefold().split()))
        sizes = [len(set(map(norm, k))) for k in r["refs"]]
        assert y["parts"] == min(sizes) and y["multiple"] == all(j >= 2 for j in sizes)
        assert y["expanded"] == x["expanded"] and y["prior"] == x["prior"]
        if y["prior"]:
            past = old[r["raw_id"]]
            prior = recompute([x["passage"][i:j] for i, j in past["spans"]], r["refs"])
            assert y["conditional"] == prior and past["exact"] == prior["exact"]
        else:
            assert y["conditional"] is None
        lookup[i] = (x, r, y)
    for arm in s.ARMS:
        seen = set()
        for row in s.rows(d, seal.payload(arm)):
            i = row["id"]
            m = row["mode"]
            assert (i, m) not in seen
            seen.add((i, m))
            x, r, y = lookup[i]
            assert row["passage"] == (x["passage_donor"] if m == "passage" else i)
            assert row["question"] == (x["question_donor"] if m == "question" else i)
            page = lookup[row["passage"]][0]
            audit(row["items"], page["passage"], r["refs"], y["scores"][arm][m])
            rows += 1
        assert len(seen) == len(cases) * len(p.VIEWS)
    return cases, rows


def summary(stats, values):
    n = len(values)
    for k in values[0]:
        total = sum(x[k] for x in values)
        val = total / n if k in ("f1", "projected_f1") else total
        assert math.isclose(stats[k], val, abs_tol=1.0e-13, rel_tol=1.0e-12)
    assert stats["accuracy"] == stats["exact"] / n
    for name, k in (("precision", "emitted"), ("recall", "expected")):
        assert stats[name] == (stats["matched"] / stats[k] if stats[k] else None)


def vector(rows, name):
    arm, contrast = name.split("-")

    def value(x):
        current = x["scores"][arm]["clean"]["pooled"]
        if contrast == "conditional":
            other = x["conditional"]
        elif contrast in s.ARMS:
            other = x["scores"][contrast]["clean"]["pooled"]
        elif contrast in p.VIEWS:
            other = x["scores"][arm][contrast]["pooled"]
        else:
            other = x["scores"][arm]["clean"][contrast]
        return [float(current[f]) - float(other[f]) for f in ("exact", "f1")]

    return np.array([value(x) for x in rows])


def resample(rows, test, n=10000):
    order = list(dict.fromkeys(x["group"] for x in rows))
    idx = {k: i for i, k in enumerate(order)}
    block = np.array([idx[x["group"]] for x in rows])
    m = len(order)
    total = np.bincount(block, minlength=m)
    v = np.concatenate([vector(rows, name) for name in test], axis=1)
    grouped = np.stack(
        [np.bincount(block, weights=col, minlength=m) for col in v.T], axis=1
    )
    draws = np.empty((n, v.shape[1]))
    rng = np.random.Generator(np.random.PCG64(30270109))
    for i in range(0, n, 200):
        h = draws[i : i + 200]
        samples = rng.integers(0, m, (len(h), m))
        w = np.bincount(
            (samples + m * np.arange(len(h))[:, None]).ravel(), minlength=m * len(h)
        ).reshape(len(h), m)
        h[:] = (w @ grouped) / (w @ total)[:, None]
    limits = np.percentile(draws, [2.5, 97.5], axis=0)
    diff = 0.0
    for i, name in enumerate(test):
        for j, key in enumerate(("exact", "f1")):
            k = i * 2 + j
            x = test[name][key]
            assert x["gains"] == np.sum(v[:, k] > 0) and x["losses"] == np.sum(
                v[:, k] < 0
            )
            diff = max(
                diff,
                abs(v[:, k].mean() - x["delta"]),
                float(abs(limits[:, k] - x["ci"]).max()),
            )
    assert diff < 1.0e-12
    return diff


def confirm(tables, stats):
    populations = defaultdict(list)
    for row in tables:
        for name in g.populations(row):
            populations[name].append(row)
    assert set(stats) == set(populations)
    diff = 0.0
    checks = 0
    for name, part in populations.items():
        detail = stats[name]
        assert (
            len(part) == detail["n"]
            and len({x["group"] for x in part}) == detail["groups"]
        )
        if detail["conditional"]:
            summary(detail["conditional"], [r["conditional"] for r in part])
        for arm, views in detail["scores"].items():
            for v, actions in views.items():
                for act, values in actions.items():
                    summary(values, [r["scores"][arm][v][act] for r in part])
        if detail["comparisons"]:
            diff = max(diff, resample(part, detail["comparisons"]))
            checks += 2 * len(detail["comparisons"])
    historical = []
    for lang in ("en", "zh"):
        old = [
            x for x in tables if x["language"] == lang and x["multiple"] and x["prior"]
        ]
        historical.append(sum(r["conditional"]["exact"] for r in old))
    assert historical == [12, 0]
    return dict(
        intervals=checks,
        difference=diff,
        groups=len(populations),
        historical=historical,
    )


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "verify.py",
        s.R / "grade.py",
        s.path("result"),
        s.path("seal"),
        "tests/test_set_scores.py",
    )
    doc = s.read("result", pin)
    d, cfg, pages = g.archive(doc["seal"])
    tables, n = check_scores(doc, d, cfg, pages)
    assert n == len(tables) * 10 and doc["seed"] == 30270109 and doc["draws"] == 10000
    audit = confirm(tables, doc["reports"])
    assert g.verdict(doc["reports"]) == doc["decision"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        records=n,
        scores=3 * n,
        decision=doc["decision"],
        audit=audit,
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
