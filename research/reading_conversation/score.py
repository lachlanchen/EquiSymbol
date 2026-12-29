"""Post-seal scoring on the original questions, with domain-stratified uncertainty."""

from collections import Counter
from statistics import mean
import sys

import numpy as np

from research.picture_conversation import grade
from . import study as t, seal
from .study import c, data

STAGE = "result"
ROWS = "grades.gz"
SUBSETS = {"first": (0,), "later": (1, 2, 3), "all": tuple(range(4))}


def opened(pin):
    sealed = t.read(seal.STAGE, pin)
    release = t.read("responses", sealed["responses"])
    stories, entries, decisions = seal.all_rows(release)
    assert entries == t.rows(sealed, seal.REPLIES) and decisions == sealed["decisions"]
    assert sealed["logical"] == len(entries) == 1200
    assert len({(r["i"], r["mode"], r["turn"]) for r in entries}) == len(entries)
    return stories, entries


def table(rows):
    def cell(group):
        if not group:
            raise ValueError("Empty slice")
        times = [r["seconds"] for r in group if r["sent"]]
        return dict(
            n=len(group),
            usable=sum(r["usable"] for r in group),
            missing=sum(r["missing"] for r in group),
            em=mean(r["em"] for r in group),
            f1=mean(r["f1"] for r in group),
            stops=dict(Counter(r["stop"] for r in group)),
            decisions=sum(r["decisions"] for r in group),
            sent=len(times),
            median_s=float(np.median(times)) if times else None,
            p95_s=float(np.percentile(times, 95)) if times else None,
        )

    return {
        k: {
            sub: cell([r for r in rows if r["mode"] == k and r["turn"] in which])
            for sub, which in SUBSETS.items()
        }
        for k in t.BRANCHES
    }


def contrasts(rows):
    lookup = {(r["domain"], r["i"], r["mode"], r["turn"]): r for r in rows}
    assert len(lookup) == len(rows)
    rng = np.random.Generator(np.random.PCG64(t.SEED))
    samples = []
    order = []
    for d in data.DOMAINS:
        indices = sorted({r["i"] for r in rows if r["domain"] == d})
        assert len(indices) == t.PER
        samples.append(len(order) + rng.integers(0, t.PER, (10000, t.PER)))
        order.extend((d, i) for i in indices)
    index = np.concatenate(samples, axis=1)
    out = {}
    for other in t.BRANCHES[1:]:
        out[other] = {}
        for key in ("f1", "em"):
            delta = np.array(
                [
                    [
                        lookup[d, i, "intact", j][key] - lookup[d, i, other, j][key]
                        for j in SUBSETS["later"]
                    ]
                    for d, i in order
                ]
            )
            draws = delta.mean(1)[index].mean(1)
            out[other][key] = dict(
                mean=float(delta.mean()),
                ci=np.percentile(draws, [2.5, 97.5]).tolist(),
                better=int((delta > 1e-12).sum()),
                worse=int((delta < -1e-12).sum()),
            )
    return out


def aggregate(grades):
    overall = table(grades)
    domains = {d: table([r for r in grades if r["domain"] == d]) for d in data.DOMAINS}
    paired = contrasts(grades)
    supports = all(x["f1"]["ci"][0] > 0 for x in paired.values())
    stable = overall["intact"]["all"]["usable"] >= 0.95 * overall["intact"]["all"]["n"]
    majority = all(row["intact"]["later"]["f1"] > 0.5 for row in domains.values())
    return dict(
        overall=overall,
        domains=domains,
        paired=paired,
        requirements=dict(
            f1_history_and_page=supports, usable=stable, domain_f1=majority
        ),
        recommend=supports and stable and majority,
    )


def main(pin):
    clock, bind = t.begin(
        STAGE, t.path("seal"), t.R / "score.py", data.R / "grade.py", t.R / "seal.py"
    )
    stories, entries = opened(pin)
    assert grade.OFFICIAL == t.OFFICIAL
    keys, official = grade.original(dict(panel=t.PANEL), stories)
    grades = []
    for r in entries:
        i = r["i"]
        tags = {k: r[k] for k in ("mode", "turn", "i")}
        sent = not r["unavailable"] and (r["mode"] != "single" or r["turn"] != 0)
        grades.append(
            dict(
                domain=stories[i]["domain"],
                sent=sent,
                seconds=r.get("seconds"),
                **tags,
                **grade.scored(official, keys[i], r),
            )
        )
    totals = aggregate(grades)
    path = {ROWS: c.rows(t.W / ROWS, grades)}
    assert t.rows(dict(files=path), ROWS) == grades
    t.issue(
        STAGE,
        clock,
        bind,
        seal=pin,
        files=path,
        references=data.DEV,
        script=t.OFFICIAL,
        seed=t.SEED,
        held="previously enrolled development panel",
        **totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
