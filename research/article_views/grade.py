"""Compare exact addressed answers. The question itself is a second image."""

from collections import Counter, defaultdict
import json
from statistics import median
import sys
import numpy as np

from equisymbol.window_reader import windows
from research.visual_desk.nhc_score import align
from . import study as s, source, seal, panel, pictures
from .study import c
from .reports import ROOT
from .panel import clean

REPORTS = "report-grades.gz"
PAPERS = "mechanism-grades.gz"
DRAWS = 10000


def keys():
    p = c.read(s.path("questions"), s.QUESTIONS)
    expected = c.read(ROOT / "keys.json", p["reference"])
    out = {}
    for q, k in zip(pictures.requests(), expected, strict=True):
        ident = k["id"]
        assert ident == q["id"] and ident not in out
        loc = {f: v for f, v in k.items() if f != "id"}
        assert c.digest(json.dumps(loc, sort_keys=True)) == q["address"]
        out[ident] = loc
    assert len(out) == 66
    return out


def location(row, meta, ans, key):
    misses = row["error"] is not None
    moved = row["method"] == "Displaced"
    g = dict(
        issue=not misses,
        known=False,
        quote=False,
        exact=False,
        located=None if moved else False,
        hit=None if moved else False,
        text=None,
        matched=[],
        input=row["page"],
        question=row["query"],
        output=None,
        ink=None,
        reference=len(key["boxes"]),
        positions=[],
        precision=None,
        recall=None,
    )
    if misses:
        return g
    a = meta["strips"]["answer"]
    exact = a["text"] is not None and clean(a["text"]) == clean(key["text"])
    g.update(
        exact=exact,
        known=a["text"] is not None,
        output=a["packet"],
        text=a["text"],
        ink=a["png"],
    )
    if meta["action"] != "quote":
        return g
    (span,) = [x for x in meta["locations"] if x["kind"] == "quote"]
    g.update(quote=True, left=span["start"], right=span["stop"])
    if moved:
        return g
    points = []
    for i, character in enumerate(ans.characters, g["left"]):
        if character is None or not character.isspace():
            x, y, X, Y = meta["strips"]["page"]["boxes"][i]
            points.append(((x + X) / 2, (y + Y) / 2))
    pairs = align(points, key["boxes"])
    n = len(pairs)
    ok = 0 < n and 5 * n >= 4 * max(len(points), g["reference"])
    g.update(
        located=ok,
        hit=ok and exact,
        positions=points,
        matched=pairs,
        precision=n / max(1, len(points)),
        recall=n / g["reference"],
    )
    return g


def reports(x):
    gold = keys()
    states = {
        q["id"]: dict(id=q["id"], group=q["report"], stratum=q["basin"], answers={})
        for q in pictures.requests()
    }
    for r, meta, ans in seal.photos(x):
        row = states[r["id"]]
        assert r["method"] not in row["answers"]
        row["answers"][r["method"]] = dict(
            seconds=r["seconds"], **location(r, meta, ans, gold[r["id"]])
        )
    assert all(tuple(row["answers"]) == panel.READERS for row in states.values())
    return list(states.values())


def mechanism(x):
    docs, _ = source.assemble(False)
    result = []
    ledgers = [s.entries(x, "typed/" + arm + ".gz") for arm in s.METHODS]
    for d, *entries in zip(docs, *ledgers, strict=True):
        views = windows(len(d["passage"]), len(d["question"]))
        eligible = sorted(
            {
                k
                for k, w in enumerate(views)
                if any(w.first <= i < w.stop for i, j in d["sites"])
            }
        )
        references = [clean(d["passage"][a:b]) for a, b in d["sites"]]
        item = dict(
            id=d["key"],
            group=d["article"],
            stratum="en",
            block=d["first"],
            paragraph=d["paragraph"],
            views=len(views),
            addresses=d["sites"],
            owners=eligible,
            answers={},
        )
        for k, x in zip(s.METHODS, entries, strict=True):
            assert x["id"] == d["key"] and k == x["condition"]
            a, b = x["start"], x["end"]
            text = x["strip"]["text"]
            item["answers"][k] = dict(
                owner=x["index"] in eligible,
                hit=(a, b) in d["sites"],
                exact=text is not None and clean(text) in references,
                known=text is not None,
                start=a,
                stop=b,
                output=x["strip"]["packet"],
                ink=x["strip"]["png"],
                index=x["index"],
            )
        result.append(item)
    return result


def totals(rows, report):
    result = {}
    for arm in panel.READERS if report else s.METHODS:
        data = [r["answers"][arm] for r in rows]
        count = dict(
            n=len(rows),
            exact=sum(x["exact"] for x in data),
            known=sum(x["known"] for x in data),
        )
        if arm != "Displaced":
            count["hit"] = sum(x["hit"] for x in data)
        if report:
            count.update(
                issued=sum(x["issue"] for x in data),
                quoted=sum(x["quote"] for x in data),
                seconds=sum(x["seconds"] for x in data),
                median=median(x["seconds"] for x in data),
            )
            if arm != "Displaced":
                groups = Counter(x["group"] for x in rows if x["answers"][arm]["hit"])
                count.update(
                    located=sum(x["located"] for x in data),
                    both=sum(v == 2 for v in groups.values()),
                )
        else:
            count.update(owner=sum(x["owner"] for x in data))
        result[arm] = count
    return dict(n=len(rows), groups=len(set(x["group"] for x in rows)), methods=result)


def contrasts(rows, cols):
    """Paired clusters in first-occurrence order, nested in source stratum."""
    groups = defaultdict(dict)
    names = []
    first = {}
    for arm, metric in cols:
        label = arm + "_" + metric
        first[label] = dict(gain=None, loss=None)
        names.append(label)
    for r in rows:
        diffs = []
        for label, (arm, field) in zip(names, cols, strict=True):
            a = r["answers"]
            difference = int(a["Across"][field]) - int(a[arm][field])
            if difference:
                change = "gain" if difference > 0 else "loss"
                if first[label][change] is None:
                    first[label][change] = r["id"]
            diffs.append(difference)
        groups[r["stratum"]].setdefault(r["group"], []).append(diffs)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    k = len(cols)
    draws = np.zeros((DRAWS, 1 + k), dtype=np.int32)
    gains = np.zeros(k, dtype=np.int32)
    losses = np.zeros(k, dtype=np.int32)
    for block in groups.values():
        mat = np.array(
            [[len(v), *np.sum(v, axis=0)] for v in block.values()], dtype=np.int32
        )
        cells = np.asarray(sum(block.values(), []), dtype=np.int32)
        gains += (cells > 0).sum(axis=0)
        losses += (cells < 0).sum(axis=0)
        n = len(mat)
        ix = rng.integers(0, n, size=(DRAWS, n))
        for start in range(0, DRAWS, 250):
            end = start + 250
            draws[start:end] += mat[ix[start:end]].sum(axis=1)
    lower, upper = np.quantile(draws[:, 1:] / draws[:, :1], [0.025, 0.975], axis=0)
    out = {}
    for i, label in enumerate(names):
        out[label] = dict(
            delta=int(gains[i] - losses[i]) / len(rows),
            gain=int(gains[i]),
            loss=int(losses[i]),
            interval=[float(lower[i]), float(upper[i])],
            first=first[label],
        )
    return out


def decision(t, d):
    v = t["methods"]
    a = v["Across"]
    tests = dict(
        half=2 * a["hit"] >= t["n"],
        quarter=4 * a["both"] >= t["groups"],
        application=d["Screenshots_hit"]["interval"][0] > 0,
        displaced=d["Displaced_exact"]["interval"][0] > 0,
        peers=a["hit"] >= max(v["Inside"]["hit"], v["Joint"]["hit"]),
    )
    return dict(
        primary=d["Inside_hit"]["interval"][0] > 0,
        criteria=tests,
        offer=all(tests.values()),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.path("seal"),
        s.ROOT / "grade.py",
        s.ROOT / "source.py",
        s.ROOT / "seal.py",
        s.ROOT / "pictures.py",
        s.ROOT / "panel.py",
        s.path("pictures"),
        s.path("mechanism"),
        "research/visual_desk/nhc_score.py",
    )
    f = s.read("seal", pin)
    assert f["verified"]
    photos = reports(s.read("pictures", f["pictures"]))
    papers = mechanism(s.read("mechanism", f["mechanism"]))
    assert len(photos) == 66 and len(papers) * 3 == f["typed"]
    metrics = [
        (k, u)
        for k in ("Inside", "Joint", "Screenshots")
        for u in ("hit", "exact", "located")
    ]
    changes = contrasts(photos, metrics + [("Displaced", "exact")])
    secondary = contrasts(
        papers, [(k, u) for k in ("Inside", "Joint") for u in ("hit", "exact", "owner")]
    )
    report = totals(photos, True)
    by = {
        q: totals([x for x in photos if x["stratum"] == q], True) for q in ("AL", "EP")
    }
    files = {
        REPORTS: c.rows(s.WORK / REPORTS, photos),
        PAPERS: c.rows(s.WORK / PAPERS, papers),
    }
    selected = decision(report, changes)
    print(selected, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        report=report,
        squad=totals(papers, False),
        basins=by,
        effects=changes,
        secondary=secondary,
        decision=selected,
        draws=DRAWS,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
