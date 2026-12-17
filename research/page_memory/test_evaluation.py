"""Fixed analytical examples for scoring, pairing, and admission."""

from __future__ import annotations

from copy import deepcopy

import pytest
from . import grade as g, lines, scans, seal


def trial(arm):
    return {k: float(arm) for k in scans.CODES}


def test_across_document_pairing():
    rows = []
    for i in range(4):
        base = {
            k: trial(k in ("original", "spatial"))
            for k in (
                "forced_page",
                "forced_local",
                "original",
                "spatial",
                "erased",
                "exchange",
                "aligned",
            )
        }
        base["page"] = trial(i != 3)
        base["local"] = trial(i == 3)
        rows.append(dict(document=int(i == 3), scores=base))
    x = scans.table(rows, draws=512)
    assert x["n"] == 4 and x["documents"] == 2
    assert x == scans.table(rows, draws=512)
    col = x["measures"]["page-local.anls"]
    assert col["mean"] == 0.5 and col["interval"] == [-1.0, 1.0]
    assert x["measures"]["page.exact"]["mean"] == 0.75


def test_threshold_distinction():
    methods = ("image", "first", "question", "system", "first_stopped", "stopped")
    rows = [
        dict(
            document=i,
            scores={
                k: trial(k in ("page", "forced_page", "spatial", "local"))
                for k in (
                    "page",
                    "forced_page",
                    "forced_local",
                    "local",
                    "erased",
                    "exchange",
                    "aligned",
                    "original",
                    "spatial",
                )
            },
            timed=dict(values={k: trial(k != "question") for k in methods}),
        )
        for i in range(10)
    ]
    x = scans.table(rows, draws=20)

    def gates():
        return scans.decision(x, x, scans.table(rows, True, draws=20), dict(images=100, recognized=99))

    check = gates()
    assert check["matched"] and check["transfer"] and not check["page_communication"]
    x["measures"]["page-spatial.exact"]["interval"][0] = -0.03
    assert not gates()["transfer"]


def test_print_pairs():
    rows = []
    for key in lines.r.NAMES:

        def pair(name):
            return [
                {
                    k: name != "erased"
                    and (name not in ("question", "qwen") or name == "qwen" and j == 0)
                    for k in lines.KEYS
                }
                for j in range(2)
            ]

        rows.append(dict(key=key, id=len(rows), scores={n: pair(n) for n in lines.ARMS}))
    stats = lines.population(rows, draws=10)
    assert stats["macro"]["measures"]["page-qwen.spelling_pair"]["mean"] == 1
    assert stats["macro"]["measures"]["page-qwen.spelling"]["mean"] == 0.5
    assert stats["pooled"]["measures"]["page-nominee.exact"]["mean"] == 0
    good = lines.decide(stats, dict(pages=100, routed=100))
    assert all(good.values())
    corrupted = deepcopy(rows)
    corrupted[0]["scores"]["page"][0]["spelling"] = False
    loss = lines.decide(lines.population(corrupted, draws=10), dict(pages=100, routed=98))
    assert not loss["spelling"] and not loss["router"] and loss["position"]


def test_cost_without_equivalence():
    full = {
        "decision": dict(transfer=True, camera=True, page_communication=True, matched=False),
        "cost": dict(hundred=True, individual=True),
    }
    half = {"decision": dict(sharing=True, matched=True, hundred=True, individual=True)}
    r = g.resolve(full, half, 19291863, 2127532032)
    assert r["ratio"] > 110 and r["transfer"] and r["below_one_percent"]
    assert not r["matched_size"] and not r["matched_time"] and not r["matched_individual"]
    full["decision"]["matched"] = True
    assert g.resolve(full, half, 1, 101)["matched_individual"]
    assert not g.resolve(full, half, 1, 100)["below_one_percent"]


def test_joint_clock():
    t = {"start": 4, "end": 7, "text": "abc", "unknown": [], "locations": [1, 2, 3]}
    assert seal.check_clock(dict(reply=t, ns=1), dict(t, score=1))
    assert not seal.check_clock(dict(reply=t, ns=3), dict(t, start=8))
    for ns in (0, True, -1, 4.0):
        with pytest.raises(ValueError):
            seal.check_clock(dict(reply=t, ns=ns), t)
    assert all(g.Path(k).is_file() for k in (*seal.CODE, *g.CODE))
