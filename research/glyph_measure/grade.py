"""Evaluate complete source cuts, pair the questions, and cluster the two seeds."""

from collections import defaultdict
import sys
import numpy as np
from research.press_test import grade as g
from . import study as s, seal, write
from .study import c

SEED = 612332
DRAWS = 10000
CONTRASTS = [(a, x) for a in s.ARMS for x in ("original", "older")]
CONTRASTS.extend([("flow", "density"), ("density", "point"), ("flow", "point")])
CONTRASTS.extend(
    (a + b, k) for a in s.ARMS for b in ("1", "2") for k in ("original", "older")
)
LEDGER = "observations.gz"


def responses(pin):
    sealed = s.read("seal", pin)
    assert sealed["verified"]
    d, data, items = seal.closed(sealed["write"])
    assert sealed["files"] == d["files"] and sealed["calls"] == d["calls"]
    assert sealed["reservation"] == d["reservation"]
    assert sealed["grids"] == len(items) * 2
    s.asset(d, write.PACK)
    return sealed, data, items, c.consume(s.W / write.LEDGER, d["files"][write.LEDGER])


def align(passage, area, r):
    sites = g.mapping(r["source"], area)
    dx = dy = 0.0
    take = 0
    for hit, (x, y, a, b) in zip(sites, r["source"], strict=True):
        if hit < 0 or passage[hit].isspace():
            continue
        l, t, w, h = area[hit]
        dx += abs(x + a - l - w) * 0.5
        dy += abs(y + b - t - h) * 0.5
        take += 1
    return dict(
        mapped=take,
        x_abs=dx,
        y_abs=dy,
        orphan=sites.count(-1),
        count=len(sites),
        extra=take - len({i for i in sites if i >= 0 and not passage[i].isspace()}),
    )


def collect(pin):
    lock, data, items, stream = responses(pin)
    gold = s.rows(data, s.GOLD)
    table = defaultdict(lambda: defaultdict(list))
    p = 0
    for item, key in zip(items, gold, strict=True):
        for k in ("i", "panel", "id"):
            assert key[k] == item[k]
        passage = key["passage"]
        for q, truth in zip(item["questions"], key["questions"], strict=True):
            assert all(q[k] == truth[k] for k in ("q", "id"))
            for form in s.FORMS:
                area = key["areas"][form]
                assert len(area) == len(passage)
                for name in write.cycle(p):
                    r = next(stream)
                    assert all(
                        r[k] == v for k, v in write.address(item, q, form, name).items()
                    )
                    stats = g.gloss(passage, area, truth, r)
                    counts = align(passage, area, r)
                    assert counts["mapped"] == counts["extra"] + stats["visible"]
                    tab = table[item["panel"]][name + "/" + form]
                    tab.append(
                        dict(
                            stats,
                            panel=item["panel"],
                            index=item["i"],
                            article=item["id"],
                            question=q["id"],
                            arm=name,
                            form=form,
                            model=r["model"],
                            path=r["auto"],
                            response=r["files"],
                            interval=r["interval"],
                            **counts,
                        )
                    )
                p += 1
        if item["i"] % 16 == 15:
            print(item["i"] + 1, p * len(s.ALL), flush=True)
    assert next(stream, None) is None and lock["calls"] == p * len(s.ALL)
    return table, lock


def counts(series):
    totals = g.public(series)
    for field in ("mapped", "x_abs", "y_abs", "orphan", "count", "extra"):
        totals[field] = sum(q[field] for q in series)
    for coord in ("x", "y"):
        totals[coord + "_mae_px"] = (
            totals[coord + "_abs"] / totals["mapped"] if totals["mapped"] else None
        )
    assert totals["visible"] + totals["extra"] == totals["mapped"]
    return totals


def cluster(cells):
    outcomes = {i: g.values(r) for i, r in cells.items()}
    n = len(next(iter(outcomes.values())))
    assert n > 0 and {len(r) for r in outcomes.values()} == {n}
    for a in s.ALL:
        outcomes[a + "/four"] = outcomes[a + "/serif"] * outcomes[a + "/jpeg"]
    for a in s.ARMS:
        for f in (*s.FORMS, "four"):
            outcomes[a + "/" + f] = 0.5 * (
                outcomes[a + "1/" + f] + outcomes[a + "2/" + f]
            )
    return outcomes, n


def paired(cells):
    masks, n = cluster(cells)
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, (DRAWS, n))
    intervals = {}
    for lhs, rhs in CONTRASTS:
        measured = {}
        for f in (*s.FORMS, "four"):
            change = masks[lhs + "/" + f] - masks[rhs + "/" + f]
            up = np.flatnonzero(change > 0)
            down = np.flatnonzero(change < 0)
            measured[f] = dict(
                mean=float(change.mean()),
                gains=len(up),
                losses=len(down),
                first_gain=int(up[0]) if len(up) else None,
                first_loss=int(down[0]) if len(down) else None,
                interval=np.percentile(change[idx].mean(1), [2.5, 97.5]).tolist(),
            )
        intervals[lhs + "-" + rhs] = measured
    details = {}
    for k, seq in cells.items():
        page = g.values(seq)
        letter = next((i for i, r in enumerate(seq) if not r["hit"]), None)
        details[k] = dict(counts(seq), first_failure=letter)
        assert (
            details[k]["hit_pairs"] == int(page.sum()) and details[k]["articles"] == n
        )
    return dict(
        n=n,
        decision_counts={k: float(t.sum()) for k, t in masks.items()},
        results=details,
        paired=intervals,
    )


def eligibility(panels, lock):
    def better(a, b, sets=s.PANELS):
        return all(
            panels[key]["paired"][a + "-" + b]["four"]["interval"][0] > 0
            for key in sets
        )

    options = {}
    added = panels["additional"]
    for a in ("flow", "density", "point"):
        tests = dict(
            beats_original=better(a, "original"),
            beats_focus=better(a, "older", ["additional"]),
            first_seed=3 * added["decision_counts"][a + "1/four"] >= added["n"],
            book=all(
                r["decision_counts"][a + "/book"] + 2
                >= r["decision_counts"]["original/book"]
                for r in panels.values()
            ),
            book_first=all(
                r["decision_counts"][a + "1/book"] + 2
                >= r["decision_counts"]["original/book"]
                for r in panels.values()
            ),
            unchanged_grid=lock["identical_grid"] == lock["grids"],
            verified=lock["verified"],
        )
        options[a] = dict(tests=tests, promote=all(tests.values()))
    return dict(
        options=options,
        main=next((k + "1" for k, v in options.items() if v["promote"]), None),
        flow_effect=better("flow", "density"),
        density_over_point=better("density", "point"),
        flow_over_point=better("flow", "point"),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.path("seal"),
        s.cmrc.s.R / "grade.py",
    )
    series, lock = collect(pin)
    panels = {name: paired(arms) for name, arms in series.items()}

    def flatten():
        for p in s.PANELS:
            for label, roster in sorted(series[p].items()):
                yield from roster

    files = {LEDGER: c.rows(s.W / LEDGER, flatten())}
    s.finish(
        "result",
        t,
        b,
        panels=panels,
        seed=SEED,
        draws=DRAWS,
        files=files,
        seal=pin,
        rows=lock["calls"],
        eligibility=eligibility(panels, lock),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
