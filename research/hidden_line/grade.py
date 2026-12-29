"""Primary and secondary field comparisons. One draw per photograph."""

import sys
from collections import Counter
import numpy as np
from research.detector_transfer import result as earlier
from research.amount_reader import grade as base, amounts
from . import study as t, seal
from .study import prev, old, c

LARGE = ("form", "questions")
SMALL = ("independent", "outside")
BASES = (*SMALL, *LARGE)
METHODS = (*t.FIT, *BASES)


def summary(rows):
    n = len(rows)
    assert n == 100 and len({r["rgb"] for r in rows}) == n
    present = np.array(
        [[v != "absent" for v in row["statuses"]] for row in rows], np.int64
    )
    picks = np.random.Generator(np.random.PCG64(t.SEED)).integers(0, n, (base.N, n))
    draws = np.array([np.bincount(p, minlength=n) for p in picks])
    tables = {k: base.tabulate(rows, k) for k in METHODS}
    stats = {}
    contrasts = {}
    m = tables["matched"]
    for k, d in tables.items():
        # All four region readers, including the restored Outside selector,
        # carry proposal sites. The original scorer names this format independent.
        if k in t.READ:
            sub = [dict(arms={"independent": row["arms"][k]}) for row in rows]
            val = base.summary(sub, "independent", d, present)
        else:
            val = base.summary(rows, k, d, present)
        if k in t.READ:
            tally = Counter()
            for row in rows:
                tally.update(row["arms"][k]["proposals"])
            val["proposals"] = dict(tally)
        val.update(
            omissions=int((d["absence_output"] * present).sum()),
            invented=int(
                (
                    (1 - present) * (1 - d["absence_output"]) * (1 - d["format_error"])
                ).sum()
            ),
        )
        stats[k] = val
        if k != "matched":
            comp = base.contrast(m, d, present, draws, k not in LARGE)
            comp["resident_ratio"] = base.interval(
                d["remaining"], m["remaining"], draws
            )
            contrasts[k] = comp
    return dict(
        count=n,
        fields=present.size,
        present=int(present.sum()),
        roles=base.D,
        status_counts=dict(Counter(x for row in rows for x in row["statuses"])),
        stats=stats,
        paired=contrasts,
    )


def decide(by_split):
    def above(controls, metric, limit):
        return all(
            by_split[s]["paired"][k][metric]["lo"] > limit
            for k in controls
            for s in old.FOLDS
        )

    goal = above(("plain", "other"), "grounded", 0)
    criteria = dict(
        all_large=above(LARGE, "exact", 0),
        all_small=above(SMALL, "exact", -0.02),
        present_all=above(BASES, "present_exact", -0.02),
    )
    good = all(criteria.values())
    hundred = {k: above(LARGE, k, 100.0) for k in ("time_ratio", "resident_ratio")}
    return dict(
        predictive_benefit=goal,
        eligible=good,
        criteria=criteria,
        speed_lower_above_100=hundred,
        hundredfold={k: good and v for k, v in hundred.items()},
    )


def main(pin):
    tick, b = t.begin(
        "result",
        t.R / "grade.py",
        t.R / "seal.py",
        t.path("seal"),
        prev.R / "result.py",
        old.R / "grade.py",
    )
    replies = seal.opened(pin)
    past, p = prev.read("result", t.PUBLISHED)
    proof, h = prev.read("recount", t.RECOUNT)
    assert proof["verified"] and proof["result"] == t.PUBLISHED
    history, _ = earlier.prior_rows()
    rows = []
    for split in old.FOLDS:
        for ordinal, ann in enumerate(old.annotations(split)):
            j = len(rows)
            r = replies[j]
            hist = history[j]
            assert r["index"] == ordinal == hist["ordinal"] and r["rgb"] == hist["rgb"]
            assert r["split"] == hist["split"] == split
            lab = amounts.label(ann)
            assert (
                lab["size"] == r["size"]
                and [q["status"] for q in lab["values"]] == hist["statuses"]
            )
            arms = {k: hist["arms"][k] for k in BASES if k != "outside"}
            for k in t.READ:
                raw = r["arms"][k]
                vals = base.scores(lab, "independent", raw)
                arms[k] = vals | dict(proposals=earlier.proposals(raw, lab, vals))
            rows.append(hist | dict(arms=arms))
    assert len(rows) == len(replies) == len(history) == 200
    stats = {f: summary([r for r in rows if r["split"] == f]) for f in old.FOLDS}
    for s, part in stats.items():
        for key in BASES:
            assert all(
                v == part["stats"][key][k]
                for k, v in past["splits"][s]["stats"][key].items()
                if k != "seconds"
            )
    c.rows(t.W / t.GRADES, rows)
    t.publish(
        "result",
        tick,
        b | p | h,
        [t.GRADES],
        seal=pin,
        draws=base.N,
        seed=t.SEED,
        splits=stats,
        decision=decide(stats),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
