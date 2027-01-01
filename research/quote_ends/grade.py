"""Every attempted problem remains in the table. Resample both questions on a shared page together."""

import sys
from collections import Counter

import numpy as np

from research.answer_bridge import grade as prev
from research.answer_bridge import population as pop

from . import emit, freeze
from research.carried_answer import population as data
from . import study as s
from .study import c
from research.crossed_lessons import grade as baseline, study as cx
from research.crossed_lessons.grade import one, SCORES, ITEMS


def targets(pin):
    sealed = s.read("freeze", pin)
    doc, panel = freeze.confirm(sealed["read"])
    assert sealed["verified"] and all(
        doc[k] == sealed[k] for k in ("weight", "population", "files")
    )
    names = {"wiki", "early", "second"}
    labels = dict(
        wiki=list(cx.rows(cx.read("population", s.PREVIOUS_DATA), data.LABELS))
    )
    if panel["development"]["count"]:
        names.add("fresh")
        labels["fresh"] = list(s.rows(panel, data.LABELS))
    assert set(sealed["checks"]) == {k + "_pictured" for k in names}
    for k, d, _ in data.previous():
        labels[k] = list(data.OLDER[k][0].rows(d, pop.PRIVATE))
    assert set(labels) == names
    for k, requests, _ in emit.sources(panel):
        for i, (r, t) in enumerate(zip(requests, labels[k], strict=True)):
            fn = {"fresh": s.key, "wiki": cx.key}.get(k)
            expected = (
                fn("case", t["original"])
                if fn
                else data.first.key("public", t["original"])
            )
            assert t["id"] == r["id"] == expected and t["i"] == r["i"] == i
            assert t["entity"] in r["first"] and t["final"] in r["second"]
    return doc, panel, labels


def extent(guess, gold):
    if not guess:
        return "absent"
    x = pop.norm(guess)
    if not x:
        return "absent"
    if x in gold:
        return "correct"
    if any(x in y or y in x for y in gold):
        return "substring"
    return "other"


def mark(d, panel, labels):
    logs = iter(s.rows(d, emit.link.LOG))
    for k, mode, requests in freeze.streams(panel):
        for i, (source, t) in enumerate(zip(requests, labels[k], strict=True)):
            item = next(logs)
            assert (item["cohort"], item["view"], item["i"], item["id"]) == (
                k,
                mode,
                i,
                source["id"],
            )
            gold = [
                {pop.norm(t["entity"])},
                {pop.norm(x) for x in [t["final"], *t["aliases"]]} - {""},
            ]
            assert all(gold)
            other = labels[k][i ^ 1]
            opposite = {pop.norm(x) for x in (other["final"], *other["aliases"])} - {""}
            if k in ("wiki", "fresh"):
                assert not opposite & gold[1]
            yield dict(
                cohort=k,
                view=mode,
                i=i,
                id=item["id"],
                pair=i // 2,
                extent={
                    a: extent(prev.value(item["rows"]["via"][a])[1], gold[1])
                    for a in s.ARMS
                },
                fields={arm: one(item["rows"], arm, gold, opposite) for arm in s.ARMS},
            )
    assert next(logs, None) is None


def summary(rows):
    n = len(rows)
    assert n > 0 and n % 2 == 0 and all(x["i"] == i for i, x in enumerate(rows))
    draw = np.random.default_rng(s.BOOT).integers(n // 2, size=(s.DRAWS, n // 2))
    table, contrasts = {}, {}

    def hit(a, k):
        return np.array([r["fields"][a]["score"][k] for r in rows], dtype="i4")

    for a in s.ARMS:
        modes = {
            k: dict(Counter(r["fields"][a]["actions"][k] for r in rows))
            for k in emit.ACTIONS
        }
        counts = {k: int(hit(a, k).sum()) for k in SCORES}
        pairs = {
            k: int(hit(a, k).reshape(-1, 2).prod(1).sum())
            for k in ("via", "direct", "both", "first", "strict")
        }
        table[a] = dict(**counts, pairs=pairs, actions=modes)
        for k in ("direct", "bare", "exchanged"):
            contrasts[a + "_via_" + k] = prev.interval(hit(a, "via"), hit(a, k), draw)
    for a, b in [("ends", "ordinary")]:
        for k in ("first", "both", "via", "direct", "donor"):
            contrasts[f"{a}_{b}_{k}"] = prev.interval(hit(a, k), hit(b, k), draw)

        def pairs_for(arm):
            return hit(arm, "strict").reshape(-1, 2).prod(1)

        diff = pairs_for(a) - pairs_for(b)
        contrasts[f"{a}_{b}_strict"] = dict(
            delta=float(diff.mean()),
            ci=np.quantile(diff[draw].mean(1), [0.025, 0.975]).tolist(),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
    both = [
        x for x in rows if all(x["fields"][arm]["score"]["first"] for arm in s.ARMS)
    ]
    extent = {k: dict(Counter(x["extent"][k] for x in both)) for k in s.ARMS}
    return dict(n=n, table=table, contrasts=contrasts, shared=len(both), extent=extent)


def decision(reports):
    p = reports.get("fresh_pictured")
    if p is None or p["n"] < 96:
        return dict(qualified=False, transfer=False, eligible=False)
    transfer = p["contrasts"]["ends_ordinary_both"]["ci"][0] > 0 and p["extent"][
        "ends"
    ].get("substring", 0) < p["extent"]["ordinary"].get("substring", 0)
    majority = 2 * p["table"]["ends"]["both"] > p["n"]
    comparison = all(
        p["contrasts"]["ends_via_" + op]["ci"][0] > 0 for op in ("bare", "exchanged")
    )
    retention = all(
        reports[name + "_pictured"]["contrasts"]["ends_ordinary_both"]["delta"] >= -0.05
        for name in ("early", "second")
    )
    return dict(
        qualified=True,
        transfer=transfer,
        majority=majority,
        comparison=comparison,
        retention=retention,
        eligible=transfer and majority and comparison and retention,
    )


def main(pin):
    t, b = s.begin(
        "result",
        c.check(s.path("freeze"), pin),
        s.R / "grade.py",
        s.R / "freeze.py",
        cx.R / "grade.py",
        cx.R / "population.py",
        c.check(cx.path("check"), s.CHECK),
        "research/answer_bridge/grade.py",
        "research/reading_windows/reserve.py",
    )
    d, panel, labels = targets(pin)
    ledger = list(mark(d, panel, labels))
    previous = cx.read("result", cx.read("check", s.CHECK)["result"])
    old = {
        x["id"]: x for x in cx.rows(previous, baseline.ITEMS) if x["view"] == "pictured"
    }
    assert len(old) == 476
    for x in ledger:
        if x["cohort"] == "fresh":
            assert x["id"] not in old
        else:
            before = old.pop(x["id"])
            assert before["fields"]["ordinary"] == x["fields"]["ordinary"]
    assert not old
    reports = {
        k + "_pictured": summary([r for r in ledger if r["cohort"] == k])
        for k in labels
    }
    gates = decision(reports)
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        files={ITEMS: c.rows(s.W / ITEMS, ledger)},
        scores=reports,
        gates=gates,
        draws=s.DRAWS,
        seed=s.BOOT,
        repeat=476,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
