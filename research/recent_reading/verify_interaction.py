"""Check the entire branch inventory and all measured preferences with exact fractions."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import sys
from zipfile import ZipFile

import numpy as np

from equisymbol.visual_dialogue import question_contrast as paths, surface
from research.question_contrast import paths as independent
from . import project, seal, interaction as measure, study as s
from .study import c


def facts(row, fork):
    """Find winners by a different ordering, then apply the optical selector itself."""

    def winner(items):
        return int(max(items, key=lambda k: (float(row[k]), -int(k))))

    x, y = winner(fork.x), winner(fork.y)
    writer = surface.Surface()
    g = int(writer.step(row))
    assert (g in fork.x) == (g == x) and (g in fork.y) == (g == y)
    f = Fraction(float(row[x])) - Fraction(float(row[y]))
    k = f * measure.DEN + y - x
    assert k.denominator == 1 and k
    assert (k > 0) == (winner((x, y)) == x)
    return dict(x=x, y=y, g=g, gap=float(f), rank=str(k.numerator), tie=f == 0)


def check(cache, arm, initial, rows, gold, record):
    base = measure.ledger(arm)
    files = {k: c.check(base / k, h) for k, h in record["files"].items()}
    score = list(c.consume(files["forks.jsonl.gz"], record["files"]["forks.jsonl.gz"]))
    assert len(score) == record["requests"] == len(gold) * 8
    positions = 0
    seen = set()
    index = {
        (x["article"], x["view"], x["question"]): x for x in rows if x["arm"] == arm
    }
    with ZipFile(files["branches.zip"]) as z:
        for j, (turn, (addr, ans)) in enumerate(
            zip(cache.turns, seal.walk(cache, arm, initial), strict=True)
        ):
            v = turn["view"]
            if v in ("no_question", "no_article"):
                continue
            a, i = turn["article"], turn["question"]
            r = score[len(seen)]
            seen.add(str(j))
            target = gold[a]
            first = paths.branches().pair(target)
            actual = tuple(ans.feedback)
            flipped = int(v.endswith("swap"))
            which = (i + flipped) % 2
            assert addr["id"] == turn["id"] and j == turn["row"]
            fixture = z.read(str(j))
            digest = c.digest(fixture)
            arr = np.frombuffer(fixture, dtype="<f4")
            assert arr.shape == (surface.SIZE,)
            verified = facts(arr, first)
            at = first.time
            prefix = len(actual) > at and all(
                actual[t] == target[which][t] for t in range(at)
            )
            pos = target[which][at]
            if prefix:
                assert verified["g"] == actual[at]
            win = verified["x"] if which == 0 else verified["y"]
            edge = verified["g"] == win
            assert r == verified | dict(
                article=a,
                row=j,
                view=v,
                q=i,
                expect=which,
                t=at,
                depth=first.depth,
                exact=index[a, v, i]["exact"],
                reached=prefix,
                branch=edge,
                leaf=pos == verified["g"],
                prefer=(int(verified["rank"]) > 0) == (which == 0),
                digest=digest,
            )
            positions += at + 1
        assert set(z.namelist()) == seen and len(seen) == len(score) == len(
            z.namelist()
        )
    assert (
        positions == record["decisions"]
        and sum(r["reached"] for r in score) == record["reached"]
    )
    return score


def reduce(table):
    """All sums before division, including exact rank ties. Order is +,-,-,+."""
    assert len(table) == 4
    k = [int(x["rank"]) for x in table]
    assert all(k)
    a, b, c, d = k
    h = a - b - c + d
    # The constructive centering witness in FourReadings.balance.
    w = Fraction(h, 4)
    r = w - a
    s = -w - c
    v = a - b - 2 * w
    assert (a + r, b + r + v, c + s, d + s + v) == (w, -w, -w, w)
    raw = [x["rank"] for x in table]
    ordinary = sum(
        (1 if j in (0, 3) else -1) * (int(t) + row["x"] - row["y"])
        for j, (t, row) in enumerate(zip(raw, table, strict=True))
    )
    assert (
        ordinary == 0 or (ordinary > 0) == (h > 0) or abs(ordinary) < 4 * surface.SIZE
    )
    flags = {
        key: all(x[key] for x in table)
        for key in ("prefer", "branch", "leaf", "exact", "reached")
    }
    assert flags["prefer"] == all(k0 > 0 for k0 in (a, -b, -c, d))
    assert not flags["prefer"] or h > 0
    assert not flags["branch"] or flags["prefer"]
    assert not flags["leaf"] or flags["branch"]
    canonical = flags["reached"] and flags["leaf"]
    return flags | dict(
        attainable=h > 0,
        neutral=h == 0,
        unperturbed_positive=ordinary > 0,
        unperturbed_zero=ordinary == 0,
        any_tie=any(x["tie"] for x in table),
        any_prefix=any(x["t"] for x in table),
        branch_off=flags["exact"] and not (flags["reached"] and flags["branch"]),
        exact_off_leaf=flags["exact"] and not canonical,
        exact_with_all_leaf=flags["exact"] and canonical,
        canonical=canonical,
        canonical_miss=canonical and not flags["exact"],
        fixed_additive_possible=(h > 0 and not flags["prefer"]),
        next_edge_ok_but_some_other_wins=flags["prefer"] and not flags["branch"],
        minimum=min(a, -b, -c, d) / measure.DEN,
        centred=float(w / measure.DEN),
        unperturbed=ordinary / (4 * measure.DEN),
        total_rank=str(h),
    )


def aggregate(ledger, articles, typed=False):
    v = ("type", "type_swap") if typed else ("intact", "swap")
    items = {(r["article"], r["q"], r["view"]): r for r in ledger if r["view"] in v}
    assert len(items) == 4 * len(articles)
    rows = [reduce([items[a, i, view] for i in (0, 1) for view in v]) for a in articles]
    count = {
        k: sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k], bool)
    }
    hist = Counter(
        f'{int(r["attainable"])}{int(r["prefer"])}{int(r["branch"])}{int(r["reached"])}{int(r["exact"])}'
        for r in rows
    )
    details = dict(
        reports=len(articles),
        questions=len(items),
        four=count,
        requests={
            k: sum(r[k] for r in items.values())
            for k in ("prefer", "branch", "leaf", "reached", "tie", "exact")
        },
        distribution=dict(sorted(hist.items())),
        quantiles=[0, 0.25, 0.5, 0.75, 1],
        gap_quantiles={
            k: np.quantile([r[k] for r in rows], [0, 0.25, 0.5, 0.75, 1]).tolist()
            for k in ("minimum", "centred", "unperturbed")
        },
    )
    return rows, details


def main(*pins):
    stage = "contrast"
    t = s.begin(stage)
    models = {
        k: s.read(measure.PREFIX + k, v) for k, v in zip(s.ARMS, pins, strict=True)
    }
    assert len({a["recount"] for a in models.values()}) == 1
    closure = models["original"]["recount"]
    rc, arms, data, rows, gold = measure.open_run(closure)
    assert rc["passed"]
    bound = rc["bindings"] | s.bind(
        s.R / "interaction.py",
        s.R / "verify_interaction.py",
        "research/question_contrast/paths.py",
        *(s.path(measure.PREFIX + a) for a in s.ARMS),
    )
    for k, r in models.items():
        assert r["arm"] == k
        bound.update(r["bindings"])
    audit = independent.audit(
        [dict(examples=[dict(target=t) for t in pair]) for pair in gold.values()]
    )
    assert audit["compared_pairs"] == len(gold)
    all_rows = []
    totals = {}
    with project.Cache(data) as cache:
        for arm in s.ARMS:
            answers = check(cache, arm, arms[arm], rows, gold, models[arm])
            totals[arm] = {}
            for mode in ("visual", "typed"):
                parts, totals[arm][mode] = aggregate(
                    answers, list(gold), mode == "typed"
                )
                all_rows.extend(
                    dict(arm=arm, mode=mode, article=a, **row)
                    for a, row in zip(gold, parts, strict=True)
                )
            print("reproduced", arm, flush=True)
    s.publish(
        stage,
        t,
        bound,
        recount=closure,
        articles=len(gold),
        requests=8 * len(gold) * len(models),
        results=totals,
        independent=audit,
        passed=True,
        distribution="attainable / prefer / branch / reached / exact",
        private=c.rows(s.W / "contrast" / "articles.jsonl.gz", all_rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
