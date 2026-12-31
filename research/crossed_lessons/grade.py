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

ITEMS = "outcomes.gz"
SCORES = (
    *emit.ACTIONS,
    "donor",
    "strict",
    "both",
    "changed",
    "bypassed",
    "first_accept",
    "second_accept",
)


def targets(pin):
    sealed = s.read("freeze", pin)
    doc, panel = freeze.confirm(sealed["read"])
    assert sealed["verified"] and all(
        doc[k] == sealed[k] for k in ("weight", "population", "files")
    )
    assert set(sealed["checks"]) == {
        "wiki_pictured",
        "wiki_typed",
        "early_pictured",
        "second_pictured",
    }
    labels = dict(wiki=list(s.rows(panel, data.LABELS)))
    for k, d, _ in data.previous():
        labels[k] = list(data.OLDER[k][0].rows(d, pop.PRIVATE))
    assert set(labels) == set(emit.SETS)
    for k, requests, _ in emit.sources(panel):
        for i, (r, t) in enumerate(zip(requests, labels[k], strict=True)):
            expected = (
                s.key("case", t["original"])
                if k == "wiki"
                else data.first.key("public", t["original"])
            )
            assert t["id"] == r["id"] == expected and t["i"] == r["i"] == i
            assert t["entity"] in r["first"] and t["final"] in r["second"]
    return doc, panel, labels


def one(parts, arm, goal, opposite):
    packets = {}
    scores = {}
    actions = {}
    for key in emit.ACTIONS:
        raw, text, mode = prev.value(parts[key][arm])
        packets[key] = raw
        actions[key] = mode
        scores[key] = int(
            text is not None and pop.norm(text) in goal[int(key != "first")]
        )
    _, after, _ = prev.value(parts["exchanged"][arm])
    donor = int(
        after is not None and pop.norm(after) in opposite and not scores["exchanged"]
    )
    scores.update(
        donor=donor,
        strict=scores["first"] * scores["via"] * donor,
        both=scores["first"] * scores["via"],
        changed=int(packets["via"] != packets["exchanged"]),
        bypassed=scores["via"] * (1 - scores["first"]),
        first_accept=int(bool(packets["first"])),
        second_accept=int(bool(packets["via"])),
    )
    return dict(packets=packets, actions=actions, score=scores)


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
            if k == "wiki":
                assert not opposite & gold[1]
            yield dict(
                cohort=k,
                view=mode,
                i=i,
                id=item["id"],
                pair=i // 2,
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
    for a, b in (
        ("ordinary", "incoming"),
        ("crossed", "incoming"),
        ("crossed", "ordinary"),
    ):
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
    return dict(n=n, table=table, contrasts=contrasts)


def decision(reports):
    primary = reports["wiki_pictured"]
    ef = primary["contrasts"]
    intervention = {
        "strict": ef["crossed_ordinary_strict"]["ci"][0] > 0,
        "both": ef["crossed_ordinary_both"]["ci"][0] >= -0.03,
    }
    apps = {}
    for a in s.FITS:
        flags = dict(
            majority=primary["table"][a]["both"] * 2 > primary["n"],
            exchange=ef[a + "_via_exchanged"]["ci"][0] > 0,
            bare=ef[a + "_via_bare"]["ci"][0] > 0,
            parent=ef[a + "_incoming_both"]["ci"][0] > 0,
            direct=ef[a + "_via_direct"]["ci"][0] > -0.03,
        )
        for k in ("early", "second"):
            prior = reports[k + "_pictured"]
            flags[k] = (
                prior["table"][a]["both"] - prior["table"]["incoming"]["both"]
            ) * 20 >= -prior["n"]
        apps[a] = flags
    policy = "incoming"
    if all(apps["ordinary"].values()):
        policy = "ordinary"
    if all(apps["crossed"].values()) and all(intervention.values()):
        policy = "crossed"
    return dict(app=apps, intervention=intervention, selected=policy)


def main(pin):
    tick, b = s.begin(
        "result",
        s.path("freeze"),
        s.R / "grade.py",
        s.R / "freeze.py",
        "research/answer_bridge/grade.py",
        "research/reading_windows/reserve.py",
        "tests/test_crossed_result.py",
    )
    d, panel, targets_by_set = targets(pin)
    ledger = list(mark(d, panel, targets_by_set))
    files = {ITEMS: c.rows(s.W / ITEMS, ledger)}
    reports = {}
    for name, view in (
        ("wiki", "pictured"),
        ("wiki", "typed"),
        ("early", "pictured"),
        ("second", "pictured"),
    ):
        reports[freeze.subset(name, view)] = summary(
            [x for x in ledger if (x["cohort"], x["view"]) == (name, view)]
        )
    gates = decision(reports)
    s.finish(
        "result",
        tick,
        b,
        freeze=pin,
        files=files,
        scores=reports,
        gates=gates,
        qualifies=gates["selected"] != "incoming",
        draws=s.DRAWS,
        seed=s.BOOT,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
