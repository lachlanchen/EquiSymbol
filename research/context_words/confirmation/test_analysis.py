"""Article weights, genuine two-question successes and non-inferiority are distinct."""

import numpy as np
from . import analysis as a


def board(k, order, win=True):
    d = {}
    for v in a.r.VIEWS:
        for name in (a.CANDIDATE, a.BASELINE, "qwen"):
            for erased in [False] if name == "qwen" else [False, True]:
                s = name + "-" + v + ("-erased" if erased else "")
                d[s] = []
                for i in range(2):
                    good = not erased and (i == 0 or (name != a.BASELINE and win))
                    d[s].append(
                        dict(
                            slot=i,
                            exact=good,
                            strict=good,
                            spelling=good,
                            both_criteria=good,
                            reachable=True,
                            timing=[
                                dict(
                                    identical=True,
                                    exact=good,
                                    spelling=good,
                                    both_criteria=good,
                                    sweep=j,
                                    physical=1,
                                    ns=500 if name == "qwen" else 5,
                                )
                                for j in range(3)
                            ]
                            if not erased and order < 16
                            else [],
                        )
                    )
    d["qwen-question"] = [dict(slot=i, exact=False) for i in range(2)]
    return dict(key=k, scores=d)


def test_joint():
    names = (a.CANDIDATE, a.BASELINE)
    gen = [board(k, i) for k in a.r.NAMES for i in range(16)]
    m = a.cost_per_hit(gen, names)
    assert m["nominee-sans"]["calls"] == 384 and m["interaction-serif"]["exact"] == 192
    assert np.isclose(m["interaction-serif"]["seconds_per_both"], 1e-8)
    r = a.summarize(gen, names, repeats=31)
    energy = {"boards": [{"uuid": "single"}]}
    n = dict(before=energy, models={"nominee": dict(inventory=dict(total=20_000_000), energy=[energy])})
    q = dict(energy=[energy], parameters=dict(learned=2127532032))
    z = a.decision(names, r, n, q, m, admitted=True)
    assert z["improves"] and z["matched_100x"] and z["matched_100x_size"]
    assert z["recommend"] and z["matched_single_100x"]
    assert not a.decision(names, r, n, q, m, admitted=False)["recommend"]
    p = r["collections"][a.r.NAMES[0]]["rates"]["vs-interaction-nominee-sans:spelling"]
    saved = p["value"]
    p["value"] = -0.04
    assert not a.decision(names, r, n, q, m, admitted=True)["recommend"]
    p["value"] = saved
    m["nominee-serif"]["unchanged"] -= 1
    assert not a.decision(names, r, n, q, m, admitted=True)["matched_100x"]
    m["nominee-serif"]["unchanged"] += 1
    r["collections"][a.r.NAMES[-1]]["rates"]["vs-qwen-nominee-serif:spelling"]["interval"][0] = -0.03001
    t = a.decision(names, r, n, q, m, admitted=True)
    assert t["speed"] and not t["quality"] and not t["matched_100x"]
    q["energy"] = [{"boards": [{"uuid": "different"}]}]
    assert not a.decision(names, r, n, q, m, admitted=True)["speed"]


def test_equal_collections_and_pairing():
    gen = [board(k, i, win=not j) for j, k in enumerate(a.r.NAMES) for i in range(5 + j)]
    t = a.summarize(gen, ("nominee",), repeats=32)
    assert t["macro"]["nominee-sans:exact:pair"]["value"] == 0.25
    assert t["macro"]["nominee-sans:exact"]["value"] == 0.625
    assert t["macro"]["vs-interaction-nominee-sans:exact:pair"]["interval"] == [0, 0]
    assert t["macro"]["reflow-nominee:exact:pair"]["interval"] == [0, 0]


def test_unequal_document_counts_share_the_timing_sample():
    from . import emit, generator
    from .. import requests, reserve

    assert generator.q is requests
    assert generator.r is reserve
    docs = [
        dict(key=k, id=f"{k}-{i}", questions=["hello", "another question"])
        for k in reserve.NAMES
        for i in range(reserve.KEEP[k])
    ]
    photos = [dict(id=x["id"], serif="a", sans="b") for x in docs]
    rows = list(emit.work(docs, photos, a.CANDIDATE))
    assert len(rows) == 432 * 8
    assert len(list(requests.sweeps(rows))) == 768
