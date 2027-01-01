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
        for arm in s.ARMS:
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
            partner = labels[name][i ^ 1]
            refs = {
                trusted.normalize(v) for v in [partner["final"], *partner["aliases"]]
            } - {""}
            # Read the physical exchanged response separately for the donor check.
            rec = r["rows"]["exchanged"][arm]
            _, text = physical(rec.get("event"))
            swap = trusted.normalize(text or "") in (refs - last)
            score.update(
                donor=int(swap),
                strict=int(swap and score["first"] and score["via"]),
                both=score["first"] & score["via"],
                changed=int(ids["via"] != ids["exchanged"]),
                bypassed=max(0, score["via"] - score["first"]),
                first_accept=int(bool(ids["first"])),
                second_accept=int(bool(ids["via"])),
            )
            assert g["fields"][arm] == dict(packets=ids, score=score, actions=actions)
            _, reply = physical(r["rows"]["via"][arm].get("event"))
            guessed = trusted.normalize(reply or "")
            ext = (
                "absent"
                if not guessed
                else "correct"
                if guessed in last
                else "substring"
                if any(guessed in y or y in guessed for y in last)
                else "other"
            )
            assert g["extent"][arm] == ext
            slot[arm] = (score, actions, ext)
        target.append(slot)
    return recovered, attempts, replies


def independent(cases, result):
    n = len(cases) // 2
    assert 2 * n == len(cases) == result["n"]
    sampled = np.random.Generator(np.random.PCG64(30270426)).integers(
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
    shared = [r for r in cases if r["ordinary"][0]["first"] * r["ends"][0]["first"]]
    assert len(shared) == result["shared"]
    for arm in s.ARMS:
        assert Counter(r[arm][2] for r in shared) == result["extent"][arm]
    assert len(result["contrasts"]) == 12
    for key, value in result["contrasts"].items():
        arm, b, k = key.split("_")
        if k == "strict":
            delta_rows = hit(arm, k).reshape(n, 2).min(1) - hit(b, k).reshape(n, 2).min(
                1
            )
            delta = (freq @ delta_rows) / n
        else:
            delta_rows = (
                hit(arm, k) - hit(b, k) if b in s.ARMS else hit(arm, b) - hit(arm, k)
            )
            delta = (freq @ (delta_rows[::2] + delta_rows[1::2])) / (2 * n)
        assert value["wins"] == int((delta_rows > 0).sum()) and value["losses"] == int(
            (delta_rows < 0).sum()
        )
        assert value["delta"] == delta_rows.mean()
        assert np.allclose(
            value["ci"], np.percentile(delta, [2.5, 97.5]), rtol=0, atol=1e-13
        )
    return len(result["contrasts"])


def approved(reports):
    if "fresh_pictured" not in reports:
        return False
    fresh = reports["fresh_pictured"]
    if fresh["n"] < 96:
        return False
    extent = fresh["extent"]
    rows = fresh["contrasts"]
    return all(
        [
            fresh["table"]["ends"]["both"] > fresh["n"] / 2,
            extent["ends"].get("substring", 0) < extent["ordinary"].get("substring", 0),
            min(
                rows[k]["ci"][0]
                for k in ("ends_ordinary_both", "ends_via_bare", "ends_via_exchanged")
            )
            > 0,
            *[
                20 * (r["table"]["ordinary"]["both"] - r["table"]["ends"]["both"])
                <= r["n"]
                for k, r in reports.items()
                if k in ("early_pictured", "second_pictured")
            ],
        ]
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
    assert set(sets) == set(result["scores"])
    assert calls == (panel["development"]["count"] + 476) * 10
    intervals = sum(independent(rows, result["scores"][k]) for k, rows in sets.items())
    ok = approved(result["scores"])
    assert ok == result["gates"]["eligible"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        weights=doc["weight"],
        requests=calls,
        packets=answers,
        independent_intervals=intervals,
        eligible=ok,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
