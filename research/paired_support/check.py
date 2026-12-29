"""Rejoin authenticated prior regions, new release actions and all paired draws."""

from collections import defaultdict
import sys
import numpy as np
from research.quote_or_silence import recount as old
from . import study as s, grade as g, seal
from .study import c, q


def audit(items, decisions, ref):
    checked = {}
    for r in items:
        k = r["id"]
        assert k not in checked
        checked[k] = r
    n = 0
    for original in old.load_rows(old.grade.LEDGER, ref["ledger"]):
        if original["kind"] == "retention":
            continue
        k = original["id"]
        new = checked.pop(k)
        for item in (
            "id",
            "language",
            "passage",
            "group",
            "absent",
            "sites",
            "overlap",
        ):
            assert new[item] == original[item], item
        assert sorted(new["answers"]) == sorted(original["answers"])
        for v, prior in original["answers"].items():
            answer = new["answers"][v]
            marks = prior["always"]
            assert all(
                answer[key] == marks[key] for key in ("spelled", "exact", "failure")
            )
            actions = decisions.pop((k, v))
            for arm in ("always", "confidence", "separated"):
                assert answer["accepted"][arm] == prior[arm]["accepted"]
            assert not answer["accepted"]["decline"]
            if answer["failure"]:
                assert actions is None and not any(answer["accepted"].values())
            else:
                assert actions["flags"] == answer["accepted"]
            n += 1
    assert not checked and not decisions and n == 23030
    return n


def table(items, task, panel):
    external = task == "transfer"
    rows = [
        r
        for r in items
        if (
            r["kind"] == "transfer"
            if external
            else r["kind"] == "dev" and r["language"] == task
        )
    ]
    passages = defaultdict(lambda: [[], []])
    for r in rows:
        passages[r["passage"]][int(r["absent"])].append(r)
    idx, w = old.independent_draws(
        rows, "domain" if external else None, "group", old.grade.SEEDS[task], 10000
    )
    assert len(rows) == panel["n"] and len(idx) == panel["families"]
    drift = []
    for v, test in panel["views"].items():
        arm = {}
        for name, stats in test["methods"].items():
            t = np.zeros((len(idx), 10))

            def outcome(row):
                answer = row["answers"][v]
                if answer["failure"]:
                    return False, False, False, False, True, False
                offered = answer["accepted"][name]
                valid = not row["absent"]
                available = bool(answer["exact"] and valid)
                return (
                    valid and offered and bool(answer["spelled"]),
                    available and offered,
                    not valid and not offered,
                    available,
                    False,
                    offered,
                )

            for row in rows:
                a = t[idx[row["group"]]]
                a[0 if row["absent"] else 1] += 1
                a[2:8] += outcome(row)
            for positive, negative in passages.values():
                for p, n in zip(positive, negative):
                    a = t[idx[p["group"]]]
                    a[8] += 1
                    a[9] += outcome(p)[1] and outcome(n)[2]
            neg, pos, typed, won, withheld, possible, failed, issued, attempts, both = (
                w @ t
            ).T
            for key, a in zip(
                ("positive", "negative", "pairs"), (pos, neg, attempts), strict=True
            ):
                assert a[0] == test[key]
            for key, a in zip(
                ("locations", "spellings", "refusals", "pairs", "failures", "released"),
                (won, typed, withheld, both, failed, issued),
                strict=True,
            ):
                assert stats[key] == a[0]
            ok = old.ratio(won, pos)
            no = old.ratio(withheld, neg)
            match = old.ratio(typed, pos)
            metrics = dict(
                location=ok,
                refused=no,
                spelling=match,
                utility=(no + ok) / 2,
                balanced_spelling=(no + match) / 2,
                retention=old.ratio(won, possible),
                precision=old.ratio(won, issued),
                response=old.ratio(issued, pos + neg),
                both=old.ratio(both, attempts),
            )
            arm[name] = metrics
            drift.extend(
                old.matches(values, stats[tag]) for tag, values in metrics.items()
            )
        for name, part in test["minus"].items():
            for k, value in part.items():
                drift.append(old.matches(arm["paired"][k] - arm[name][k], value))
    return drift


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        q.HERE / "recount.py",
        s.R / "check.py",
        *g.bindings(),
    )
    result = s.read("result", pin)
    stamp, data, bound, source = g.inputs(result["seal"])
    old_result = c.read(q.OUT / "grade.json", s.GRADE)
    cases = list(s.rows(result, g.ITEMS))
    clock = list(s.rows(result, g.CLOCK))
    assert len(clock) == 256
    choices = {(r["id"], r["view"]): r["decision"] for r in s.rows(stamp, seal.ACTIONS)}
    count = audit(cases, choices, old_result)
    drift = []
    for domain, part in result["tasks"].items():
        errors = table(cases, domain, part)
        drift.extend(errors)
        print(domain, len(errors), max(errors), flush=True)
    for k in ("en", "zh"):
        drift.extend(old.speed(clock, k, result["speed"][k], 10000))
    previous = old.load_rows(old.grade.SPEED, old_result["timings"])
    for case, p, r in zip(
        clock, previous, s.rows(data, g.w.names("time")[0]), strict=True
    ):
        for key in p:
            if not key.startswith("reader"):
                assert p[key] == case[key]
        assert case["reader"] == r["elapsed"] and case["id"] == r["id"]
        assert case["reader_failed"] == bool(r["failure"])
        if not r["failure"]:
            assert case["reader_no"] != r["decision"]["paired"]["accepted"]
    assert result["decision"] == g.criteria(result["tasks"])
    s.end(
        "check",
        t,
        b,
        result=pin,
        n=count,
        calls=len(clock),
        contrasts=len(drift),
        maximum=max(drift),
        decision=result["decision"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
