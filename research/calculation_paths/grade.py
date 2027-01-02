"""Estimate the gain per request. All trajectories were sealed before grading."""

from collections import Counter
import sys
import numpy as np

from research.written_numbers import arithmetic as math
from . import study as s, panel, emit
from .study import c

CODE = [
    *emit.CODE,
    s.R / "reopen.py",
    s.R / "grade.py",
    "research/written_numbers/reopen.py",
    "research/written_numbers/arithmetic.py",
]
DATA = "scores.gz"
MEMBERS = ("single", "initial", "vote")
FIELDS = ("exact", "joint")
DRAWS = 10000


def grade(questions, labels, replies):
    for q, label, d in zip(questions, labels, replies, strict=True):
        assert label["key"] == q["key"] == d["key"]
        x = label["answer"]
        paths = d["paths"]
        j = d["choice"]

        def one(p):
            return math.grade(p, "work", x)

        raw = [one(p) for p in paths]
        first = paths[0] if paths else None
        pick = paths[j["index"]] if paths else None
        oracle = {k: int(any(p[k] for p in raw)) for k in FIELDS}
        summary = {
            name: one(p)
            for name, p in zip(MEMBERS, (d["ordinary"], first, pick), strict=True)
        }
        yield dict(
            key=q["key"],
            corpus=q["corpus"],
            group=q["group"],
            overlap=q["fit_overlap"],
            paths=raw,
            oracle=oracle,
            results=summary,
            selection=j,
            status=d["status"],
            chosen=pick["output"] if pick else None,
            unchanged=int(first == pick),
            accepted=bool(pick and pick["stop"] == "eos"),
        )


def estimate(part):
    group = {}
    names = []
    for r in part:
        names.append(group.setdefault(r["group"], len(group)))
    g = len(group)
    counts = np.bincount(names)
    differences = {}
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draw = rng.integers(0, g, size=(DRAWS, g), dtype=np.int64)
    size = counts[draw].sum(axis=1)
    for field in FIELDS:
        y = np.array([r["results"]["vote"][field] for r in part])
        for arm in ("initial", "single"):
            x = np.array([r["results"][arm][field] for r in part])
            diff = y - x
            totals = np.bincount(names, weights=diff)
            values = totals[draw].sum(axis=1) / size
            lower, upper = np.quantile(values, [0.025, 0.975])
            differences[arm + "_" + field] = dict(
                difference=float(diff.mean()),
                lower=float(lower),
                upper=float(upper),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
            )
    table = {k: Counter() for k in MEMBERS}
    samples = Counter()
    oracle = Counter()
    size = Counter()
    votes = Counter()
    choices = Counter()
    path_count = 0
    for r in part:
        for k in MEMBERS:
            table[k].update(r["results"][k])
        for item in r["paths"]:
            samples.update(item)
        oracle.update(r["oracle"])
        d = r["selection"]
        if d:
            path_count += len(r["paths"])
            size[str(d["prefix"])] += 1
            votes[str(d["support"])] += 1
            choices[str(d["index"])] += 1
    decisive = sum(int(i) * n for i, n in size.items())
    return dict(
        requests=len(part),
        groups=g,
        overlap=sum(int(q["overlap"]) for q in part),
        differences=differences,
        arms=table,
        sample_totals=samples,
        possible=oracle,
        prefix=size,
        support=votes,
        positions=choices,
        paths=path_count,
        necessary=decisive,
        skippable=path_count - decisive,
    )


def criteria(reports):
    return {
        field: bool(
            reports["main"]["differences"]["initial_" + field]["lower"] > 0
            and all(
                reports[k]["differences"]["initial_" + field]["difference"] >= -0.03
                for k in ("symbolic", "zh")
            )
        )
        for field in FIELDS
    }


def main(pin):
    t, b = s.begin("grade", *CODE, c.check(s.path("reopen"), pin))
    closed = s.read("reopen", pin)
    base = s.read("panel", closed["panel"])
    saved = s.read("emit", closed["emit"])
    assert saved["panel"] == closed["panel"] and saved["slots"] == 9
    for doc in (saved, base):
        for name in doc["files"]:
            s.file(doc, name)
    rows = list(
        grade(
            s.rows(base, panel.QUESTIONS),
            s.rows(base, panel.LABELS),
            s.rows(saved, emit.REPLIES),
        )
    )
    assert len(rows) == s.COUNT
    sections = {k: [q for q in rows if q["corpus"] == k] for k in s.LANGS}
    reports = {key: estimate(part) for key, part in sections.items()}
    assert [len(part) for part in sections.values()] == [1319, 400, 250]
    ok = criteria(reports)
    retained = [r for r in sections["main"] if not r["overlap"]]
    filtered = estimate(retained) if len(retained) < 1319 else reports["main"]
    print(
        ok,
        [
            (k, x["arms"]["initial"]["exact"], x["arms"]["vote"]["exact"])
            for k, x in reports.items()
        ],
        flush=True,
    )
    files = {DATA: c.rows(s.W / DATA, rows)}
    s.finish(
        "grade",
        t,
        b,
        reopen=pin,
        emit=closed["emit"],
        panel=closed["panel"],
        files=files,
        sections=reports,
        main_without_overlap=filtered,
        decisions=ok,
        eligible=all(ok.values()),
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
