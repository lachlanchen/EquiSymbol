"""Paired article scores for successive photographed questions."""

import sys
import numpy as np
from research.reading_conversation import score as base
from research.picture_conversation import grade, data
from research.turn_memory import link
from . import seal, study as s
from .study import c, first

T = link.s
FILES = (
    *seal.FILES,
    s.path("seal"),
    s.R / "grade.py",
    first.R / "score.py",
    first.path("result"),
    T.R / "link.py",
    T.R / "grade.py",
    T.path("result"),
    T.path("link"),
    data.R / "grade.py",
)
ROWS = "scores.gz"
COLUMNS = ("f1", "em", "usable")


def old(pin, stories):
    previous = T.read("link", pin)
    assert (
        previous["choice"] == "motion"
        and previous["companion"] == s.EARLIER
        and pin == s.CROSS
    )
    thin = T.read("check", previous["native"])
    score = T.read("result", thin["result"])
    large = first.read("check", s.EARLIER)
    v = first.read("result", large["result"])
    docs, public = base.opened(v["seal"])
    assert docs == stories
    ids, inputs = link.inputs(stories)
    assert len(inputs) == 400
    for r in T.rows(score, link.g.TABLE):
        if r["mode"] == "archive" and r["arm"] == "motion":
            i = ids[r["index"]]
            assert stories[i]["domain"] == r["domain"]
            yield dict(
                mode="motion",
                i=i,
                turn=r["turn"],
                domain=r["domain"],
                usable=r["valid"],
                f1=r["f1"],
                em=r["em"],
            )
    for g, a in zip(first.rows(v, base.ROWS), public, strict=True):
        assert all(g[k] == a[k] for k in ("i", "mode", "turn"))
        if g["mode"] in ("intact", "single"):
            yield dict(g, mode="earlier" if g["mode"] == "intact" else "single")


def summary(arr):
    x = arr.reshape(-1, 3)
    return dict(
        n=len(x),
        **dict(zip(COLUMNS, x.mean(axis=0).tolist())),
        completed=int(x[:, 2].sum()),
    )


def analyze(stories, rows, equal):
    x = {label: np.full((100, 4, 3), np.nan) for label in s.LABELS}
    for v in rows:
        i, j = v["i"], v["turn"]
        assert 0 <= i < 100 and 0 <= j < 4 and v["domain"] == stories[i]["domain"]
        row = x[v["mode"]][i, j]
        assert np.isnan(row).all()
        row[:] = [v[k] for k in COLUMNS]
    assert len(rows) == 2000 and all(np.isfinite(m).all() for m in x.values())
    groups = [v["domain"] for v in stories]
    assert all(groups.count(k) == 20 for k in data.DOMAINS)
    indices = link.sample(groups, data.DOMAINS, first.SEED, 10000)
    by_domain = {
        d: {name: summary(m[np.array(groups) == d, 1:]) for name, m in x.items()}
        for d in data.DOMAINS
    }
    comparisons = {k: link.compare(x["page"], x[k], indices) for k in s.LABELS[1:]}
    details = {
        k: dict(
            all=summary(v),
            later=summary(v[:, 1:]),
            positions=[summary(v[:, j]) for j in range(4)],
        )
        for k, v in x.items()
    }

    def lo(k):
        return comparisons[k]["later"]["f1"]["interval"][0]

    conditions = dict(
        stable=equal["intact"] == 100,
        usable=details["page"]["all"]["completed"] >= 380,
        domain=all(r["page"]["f1"] > 0.5 for r in by_domain.values()),
        better=lo("earlier") > 0,
        grounded=lo("exchanged") > 0,
        retains=lo("single") > -0.03,
    )
    eligible = all(conditions.values())
    return dict(
        details=details,
        domains=by_domain,
        pairs=comparisons,
        requirements=conditions,
        application=eligible,
        benefit=lo("single") > 0 and lo("exchanged") > 0,
        seed=first.SEED,
        draws=10000,
    )


def main(pin, links):
    stage = "result"
    start, b = s.begin(stage, *FILES)
    stories, cards, closed = seal.opened(pin)
    assert grade.OFFICIAL == first.OFFICIAL
    keys, official = grade.original(dict(panel=first.PANEL), stories)
    rows = list(old(links, stories))
    for r in cards:
        i = r["i"]
        rows.append(
            dict(
                i=i,
                domain=stories[i]["domain"],
                turn=r["turn"],
                mode="page" if r["mode"] == "intact" else "exchanged",
                **grade.scored(official, keys[i], r),
            )
        )
    result = analyze(stories, rows, closed["first_equal"])
    files = {ROWS: c.rows(s.W / ROWS, rows)}
    assert s.rows(dict(files=files), ROWS) == rows
    s.issue(
        stage,
        start,
        b,
        seal=pin,
        link=links,
        files=files,
        references=data.DEV,
        script=first.OFFICIAL,
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
