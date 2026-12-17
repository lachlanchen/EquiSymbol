"""Checks that use synthetic records and no held reference material."""

from itertools import product
import json
import pytest
from radial.stream_folio import Folio, Glyph
from . import cover, result, produce, articles
from equisymbol.strip_writer import Choice, Response


def literal_dp(s, literals, t):
    cost = [0] + [len(t) + 1] * len(t)
    valid = {(v,) for v in literals} | {s[p:q] for p in range(len(s)) for q in range(p + 1, len(s) + 1)}
    for p in range(len(t)):
        for a in valid:
            if t[p : p + len(a)] == a:
                cost[p + len(a)] = min(cost[p + len(a)], cost[p] + 1)
    return cost[-1] if cost[-1] <= len(t) else None


def test_minimum_visible_cover():
    n = 0
    for i, j in product(range(5), range(6)):
        for x in product([0, 1], repeat=i):
            for y in product([0, 1, 2], repeat=j):
                assert cover.minimum_parts(x, [1], y) == literal_dp(x, [1], y)
                n += 1
    assert n == 11284
    assert cover.possible((1,), [2], (2,) * 63)["expressible"]
    assert not cover.possible((1,), [2], (2,) * 64)["expressible"]
    assert not cover.possible((1,), [2], (0,))["expressible"]


def test_bootstrap_counts_whole_families():
    rows = [
        dict(
            family=i,
            grades=dict(
                combined=dict(hit=(i != 0)), first=dict(hit=(i == 0)), individual=dict(hit=(i != 0))
            ),
        )
        for i in [0, 0, 0, 1]
    ]
    result0 = result.compare(rows, "hit", result.gen.RUNS, 451)
    assert result0["first"] == dict(gains=1, losses=3, difference=-0.5, interval=[-1.0, 1.0])
    assert result0["individual"]["interval"] == [0.0, 0.0]
    assert result0 == result.compare(rows, "hit", result.gen.RUNS, 451)


def test_practical_thresholds_and_training_contrast():
    x = dict(
        families=24,
        n=100,
        success=dict(combined=80),
        comparisons={"full": dict(interval=[-0.0499, 0]), "first": dict(interval=[-0.0299, 0.2])},
    )
    views = {name: dict(intact=x, substitute=x) for name in ("dev", "test")}
    higher = dict(comparisons=dict(first=dict(interval=[0.01, 0.09])))
    assert result.qualify(higher, views)["practical_parity"]
    assert result.qualify(higher, views)["grouping_advantage"]
    x["comparisons"]["full"]["interval"][0] = -0.05
    assert not result.qualify(higher, views)["practical_parity"]
    x["comparisons"]["first"]["interval"][0] = -0.03
    assert not result.qualify(higher, views)["grouping_advantage"]


def test_address_archive_and_missing_record():
    ink = Glyph(2, 1, bytes(range(8)))
    x = Folio((ink, ink, ink))
    q = articles.Request("earlier", 1, "given", x, x, x)
    issued = Response(x, "eos", (Choice("copy", 0, 3, 0.91, 1), Choice("stop", -1, 0, 0.8, 1)))
    read = json.loads(json.dumps(produce.capture(issued)))
    assert produce.recover(q, (), read) == issued
    read["actions"][0][2] = 2
    with pytest.raises(ValueError):
        produce.recover(q, (), read)
    req = articles.Request("earlier", 1, "opened", x, None, None)
    with pytest.raises(ValueError):
        produce.recover(req, (), read)
    blank = Response(Folio(()), "no_page", ())
    assert produce.recover(req, (), produce.capture(blank)) == blank


def test_clustering_in_four_requests():
    def grade():
        names = "entry name tone valid ended two first second reversed pictures language literal main cited statement numbered_statement full_statement grounded construction ordered initial strict"
        return dict.fromkeys(names.split(), True)

    rows = [
        dict(
            family=i,
            language=lang,
            reverse=rev,
            grades={a: grade() for a in (*result.gen.RUNS, "guided")},
        )
        for i, lang, rev in product(range(7), ("en", "zh"), (False, True))
    ]
    m = result.pictures(rows, True)
    assert m["success"]["combined"] == 28 and m["by_language"]["zh"]["both_orders"]["first"] == 7
    assert m["complete_out_of_four"]["guided"] == [0, 0, 0, 0, 7]
    assert m["comparisons"]["guided"]["interval"] == [0.0, 0.0]
