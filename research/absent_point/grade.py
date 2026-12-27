"""Matched questions. A correct pair must give both drawings, in both orders."""

from collections import Counter
from functools import lru_cache
import sys
import numpy as np

from research.point_and_read.grade import control
from . import study as s, write as w
from .study import c, p

VIEWS = ("standard", "serif")
MODES = ("first", "second")
HITS = "outcomes.jsonl.gz"


def row(split, plan, case, view, answers, sheet):
    subject = (
        plan["groups"][case["group"]]["members"][case["member"]]
        if split == "fresh"
        else plan["people"][case["family"]]
    )
    h = subject["head"]
    goal = [plan["keys"][f] for f in case["fields"]]
    want = [subject["pictures"].get(f) for f in case["fields"]]
    missing = case["order"] == "absent"
    assert missing == (None in want)
    raw = case["files"][view]
    results = {}
    for name, d in answers.items():
        assert raw == d["source"] and d["key"] == f'{split}-{case["index"]}-{view}'
        seq = d["focus"]["order"]
        right = d["head"] == h
        ordered = goal == seq["captions"]
        answered = bool(d["cells"])
        available = not missing and view != "erased"
        closed = (
            right
            and ordered
            and (
                (
                    d["status"] == "unavailable"
                    and not answered
                    and d["stop"] == "abstain"
                )
                if missing
                else available
                and d["status"] == "complete"
                and d["stop"] == "complete"
                and d["cells"] == want
            )
        )
        issued = sheet(d["head"]) if d["head"] is not None else None
        base = control(seq, issued)
        assert base["cells"] == d["cells"] and (
            issued is None or base["status"] == d["status"]
        )
        invariant = True
        blank = False
        for title in {d["head"], h} - {None}:
            t = sheet(title)
            usual = control(seq, t)
            invariant &= control(seq, t.rotated()) == usual
            blank |= bool(control(seq, t, labels=False)["cells"])
        results[name] = dict(
            status=d["status"],
            head=d["head"],
            hit=closed,
            ordered=ordered,
            opened=right,
            issued=answered,
            cells=d["cells"],
            captions=seq["captions"],
            stop=d["stop"],
            first=d["focus"]["points"][0]["frame"],
            receipt=d["receipt"],
            eqg=d["packet"],
            invariant=invariant,
            blank=blank,
            margin_mode=d["margin_mode"],
            margin_empty=d["margin_empty"],
            margin_majority=d["margin_majority"],
            margin_mass=d["margin_mass"],
        )
    return dict(
        split=split,
        lang=case["lang"],
        view=view,
        direction=case["order"],
        style=case["style"],
        index=case["index"],
        source=raw,
        family=case["family"],
        group=case.get("group", case["family"]),
        head=h,
        fields=case["fields"],
        expected=want,
        goals=goal,
        arms=results,
    )


def contrast(a, b, ng, ix):
    """Preserve dependence among two subjects, two orders and shared frames."""
    delta = np.asarray(a, dtype=np.int8) - np.asarray(b, dtype=np.int8)
    assert delta.shape == (ng * 2,)
    block = delta.reshape(ng, 2).mean(1)
    return dict(
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        delta=float(delta.mean()),
        interval=np.quantile(block[ix].mean(1), [0.025, 0.975]).tolist(),
    )


def tally(rows, names, ix):
    ng = len(ix[0])
    families = sorted({r["family"] for r in rows})
    n = len(families)
    assert families == list(range(n))
    assert len(rows) == n * 8

    def lookup(k, side, d):
        a = sorted(
            [r for r in rows if r["view"] == side and r["direction"] in d],
            key=lambda x: (x["family"], x["direction"]),
        )
        assert [(r["family"], r["direction"]) for r in a] == [
            (f, z) for f in families for z in d
        ]
        return [r["arms"][k] for r in a]

    fresh = rows[0]["split"] == "fresh"
    all_scores = {}
    vectors = {}
    controls = sorted(
        [r for r in rows if r["view"] == "erased"],
        key=lambda x: (x["family"], x["direction"]),
    )
    assert len(controls) == n * 2 and ng * (2 if fresh else 1) == n
    if fresh:
        assert all(r["family"] // 2 == r["group"] for r in rows)
        assert all(
            controls[i]["source"] == controls[i + 2]["source"]
            for i in range(len(controls))
            if i % 4 < 2
        )
        for i, x in enumerate(controls):
            if i % 4 >= 2:
                continue
            for arm in names:
                a, b = x["arms"][arm], controls[i + 2]["arms"][arm]
                assert all(
                    a[f] == b[f]
                    for f in ("head", "status", "stop", "cells", "eqg", "margin_mass")
                )
        controls = [r for r in controls if r["family"] % 2 == 0]
    for k in names:
        scores = {}
        both = {}
        for v in VIEWS:
            a = lookup(k, v, MODES)
            z = lookup(k, v, ["absent"])
            both[v] = [
                x["hit"] and y["hit"] for x, y in zip(a[::2], a[1::2], strict=True)
            ]
            scores[v] = dict(
                opened=sum(x["opened"] for x in a),
                ordered=sum(x["ordered"] for x in a),
                issued=sum(x["issued"] for x in a),
                hits=sum(x["hit"] for x in a),
                both=sum(both[v]),
                absent_correct=sum(x["hit"] for x in z),
                absent_issued=sum(x["issued"] for x in z),
                margin_majority=sum(x["margin_majority"] for x in a),
            )
        partial = (
            {
                q: [x and y for x, y in zip(u[::2], u[1::2], strict=True)]
                for q, u in both.items()
            }
            if fresh
            else {}
        )
        both["both_prints"] = [x and y for x, y in zip(*both.values(), strict=True)]
        styles = {r["family"]: r["style"] for r in rows}
        bystyle = {}
        for style in sorted(set(styles.values())):
            at = [f for f in families if styles[f] == style]
            bystyle[str(style)] = dict(
                n=len(at),
                **{q: sum(values[f] for f in at) for q, values in both.items()},
            )
        ctrl = [r["arms"][k] for r in controls]
        both["safe"] = [not x["issued"] for x in ctrl]
        vectors[k] = both
        pair4 = (
            sum(all(u[i] for u in partial.values()) for i in range(ng))
            if fresh
            else None
        )
        all_scores[k] = dict(
            views=scores,
            all_four=sum(both["both_prints"]),
            groups_both={v: sum(a) for v, a in partial.items()},
            groups_four=pair4,
            frames=bystyle,
            erased=dict(
                n=len(ctrl),
                issued=sum(x["issued"] for x in ctrl),
                last=sum(x["margin_mode"] for x in ctrl),
                outside=sum(x["margin_empty"] for x in ctrl),
                certified=sum(x["margin_majority"] for x in ctrl),
                mass=sum(x["margin_mass"] for x in ctrl) / len(ctrl),
            ),
            statuses=Counter(r["arms"][k]["status"] for r in rows),
        )
    changes = {}
    if fresh:
        for k in names:
            if k == "absence":
                continue
            changes[k] = {
                q: contrast(ordered, vectors[k][q], ng, ix)
                for q, ordered in vectors["absence"].items()
            }
    return dict(subjects=n, groups=ng, comparisons=changes, arms=all_scores)


def checks(which):
    tests = {}
    for lang, body in which.items():
        stats = body["arms"]["absence"]
        tests[lang + "_erased"] = 20 * stats["erased"]["issued"] <= stats["erased"]["n"]
        for side, rec in stats["views"].items():
            tests[lang + "_" + side + "_both"] = 4 * rec["both"] >= 3 * body["subjects"]
            tests[lang + "_" + side + "_missing"] = (
                20 * rec["absent_issued"] <= body["subjects"]
            )
    return tests


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", p.R / "grade.py", s.path("sealed"))
    sealed = s.read("sealed", pin)
    assert sealed["verified"]
    book = p.atlas.Atlas()

    @lru_cache(maxsize=384)
    def table(h):
        return p.prior.table(book, h)

    streams = {
        k: c.consume(s.W / k / "verified.jsonl.gz", sealed["arms"][k]["ledger"])
        for k in s.ARMS
    }
    rows = []
    outcomes = {}
    for split, d, _ in w.plans(sealed["reservation"]):
        names = s.ARMS if split == "fresh" else s.ARMS[1:]
        batch = []
        for i, view, h in w.write.cases(d):
            item = row(
                split,
                d,
                d["cases"][i],
                view,
                {k: next(streams[k]) for k in names},
                table,
            )
            assert item["source"] == h
            batch.append(item)
        groups = len({r["group"] for r in batch})
        ix = np.random.Generator(np.random.PCG64(s.SEED)).integers(
            groups, size=(10000, groups)
        )
        outcomes[split] = {
            lang: tally([r for r in batch if r["lang"] == lang], names, ix)
            for lang in ("en", "zh")
        }
        rows.extend(batch)
    assert all(next(pool, None) is None for pool in streams.values())
    primary = outcomes["fresh"]
    tests = checks(primary)
    tests["erasure_gain"] = (
        primary["zh"]["comparisons"]["control"]["safe"]["interval"][0] > 0
    )
    for lang in primary:
        tests[lang + "_coverage"] = (
            primary[lang]["comparisons"]["control"]["standard"]["interval"][0] >= -0.05
        )
    tests["rotation"] = all(x["invariant"] for r in rows for x in r["arms"].values())
    tests["require_labels"] = not any(
        x["blank"] for r in rows for x in r["arms"].values()
    )
    old = checks(outcomes["diagnostic"])
    timing = {
        k: {a: z[a] for a in ("fresh", "first", "load", "warm", "total")}
        for k, h in sealed["pins"].items()
        for z in [s.read("write-" + k, h)]
    }
    s.publish(
        "result",
        t,
        b,
        sealed=pin,
        views=len(rows),
        answers=sum(len(r["arms"]) for r in rows),
        ledger=c.rows(s.A / HITS, rows),
        performance=outcomes,
        checks=tests,
        old_checks=old,
        registered=all(tests.values()),
        eligible_default=all(tests.values()) and all(old.values()),
        timings=timing,
        seed=s.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
