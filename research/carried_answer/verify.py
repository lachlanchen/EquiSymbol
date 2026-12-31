"""Read PNGs and packets independently and recompute counts and paired intervals."""

import sys
from collections import Counter
from zipfile import ZipFile

import numpy as np

from research.answer_bridge import check as trusted

from . import emit, grade
from . import study as s


def inspect(z, doc, marks, labels):
    physical = trusted.read(z)
    recovered = {}
    attempts, replies = 0, 0
    for r, g in zip(s.rows(doc, emit.link.LOG), marks, strict=True):
        name, i = r["cohort"], r["i"]
        ref = labels[name][i]
        where = name + "_" + r["view"]
        target = recovered.setdefault(where, [])
        assert (
            i == g["i"] == len(target) and name == g["cohort"] and i // 2 == g["pair"]
        )
        assert g["id"] == r["id"] == ref["id"] and r["view"] == g["view"]
        first = trusted.normalize(ref["entity"])
        last = {trusted.normalize(t) for t in [ref["final"], *ref["aliases"]]} - {""}
        assert first and last
        slot = {}
        for arm in ("incoming", "carry"):
            score, actions, ids = {}, {}, {}
            for op in ("first", "bare", "direct", "via", "exchanged"):
                d = r["rows"][op][arm]
                image, text = physical(d.get("event"))
                attempts += 1
                replies += int(image is not None)
                value = trusted.normalize(text or "")
                score[op] = int(value == first if op == "first" else value in last)
                ids[op] = image
                actions[op] = d.get("error") or (
                    "decline" if not image else d["event"]["response"]["operation"]
                )
            score.update(
                both=score["first"] & score["via"],
                changed=int(ids["via"] != ids["exchanged"]),
                bypassed=max(0, score["via"] - score["first"]),
                first_accept=int(bool(ids["first"])),
                second_accept=int(bool(ids["via"])),
            )
            assert g["fields"][arm] == dict(packets=ids, score=score, actions=actions)
            slot[arm] = (score, actions)
        target.append(slot)
    return recovered, attempts, replies


def independent(cases, result):
    n = len(cases) // 2
    assert 2 * n == len(cases) == result["n"]
    sampled = np.random.Generator(np.random.PCG64(30270424)).integers(
        n, size=(10000, n)
    )
    freq = np.stack([np.bincount(v, minlength=n) for v in sampled])

    def hit(arm, key):
        return np.array([r[arm][0][key] for r in cases])

    for arm, totals in result["table"].items():
        for k, v in totals.items():
            if k == "pairs":
                for t, cnt in v.items():
                    flags = hit(arm, t)
                    assert int((flags[::2] & flags[1::2]).sum()) == cnt
            elif k == "actions":
                for op, cnt in v.items():
                    assert cnt == Counter(z[arm][1][op] for z in cases)
            else:
                assert hit(arm, k).sum() == v
    assert len(result["contrasts"]) == 10
    for key, value in result["contrasts"].items():
        arm, b, k = key.split("_")
        diff = hit(arm, k) - hit(b, k) if b == "incoming" else hit(arm, b) - hit(arm, k)
        delta = (freq @ (diff[::2] + diff[1::2])) / (2 * n)
        assert value["wins"] == (diff > 0).sum() and value["losses"] == (diff < 0).sum()
        assert value["delta"] == diff.mean()
        assert np.allclose(
            value["ci"], np.percentile(delta, [2.5, 97.5]), rtol=0, atol=1e-13
        )
    return len(result["contrasts"])


def approved(t):
    w = t["contrasts"]
    diff = min(
        w[k]["ci"][0]
        for k in ("carry_via_bare", "carry_via_exchanged", "carry_incoming_both")
    )
    return (
        t["table"]["carry"]["both"] > t["n"] / 2
        and diff > 0
        and w["carry_via_direct"]["ci"][0] > -3 / 100
    )


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        s.R / "verify.py",
        s.R / "grade.py",
        "research/answer_bridge/check.py",
    )
    result = s.read("result", pin)
    doc, panel, labels = grade.targets(result["freeze"])
    grades = s.rows(result, grade.ITEMS)
    with ZipFile(s.file(doc, emit.link.INK)) as z:
        sets, calls, answers = inspect(z, doc, grades, labels)
    assert (
        set(sets)
        == set(result["scores"])
        == {"wiki_pictured", "wiki_typed", "early_pictured", "second_pictured"}
    )
    assert calls == (2 * panel["development"]["count"] + 128 + 92) * 10
    intervals = sum(independent(rows, result["scores"][k]) for k, rows in sets.items())
    primary = result["scores"]["wiki_pictured"]
    assert approved(primary) == result["qualifies"] == all(result["gates"].values())
    s.finish(
        "check",
        t,
        b,
        result=pin,
        weights=doc["weight"],
        requests=calls,
        packets=answers,
        independent_intervals=intervals,
        qualifies=approved(primary),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
