import numpy as np

from research.glyph_reentry import result as r, recount as z


def scored(k):
    def view(v):
        answer = bool(k % 3 == 0)
        records = {}
        for j, a in enumerate(r.ALL):
            iou = (k * j + v) % 9 / 8.0
            hit = iou >= 0.5
            records[a] = dict(hit=hit, joint=hit and answer, iou=iou)
        return dict(arms=records, exact=answer, blank=False, finished=True)

    return dict(
        views=dict(intact=view(1), exchanged=view(3)),
        image=str(k // 3),
        proposals=3,
        offered=True,
        highest=0.9,
        named=dict(hit=k % 2 == 0, iou=float(k % 2 == 0)),
    )


def test_weighting():
    cases = [scored(i) for i in range(23)]
    ids = [k["image"] for k in cases]
    pi = r.intervals(ids, [r.transitions(x) for x in cases], 555)
    z.compare(z.recalculate(ids, z.differences(cases), 555), pi)
    z.compare(z.totals(cases), r.tally(cases))
    nominal = {k: dict(low=0.01) for k in pi}
    pairs = dict(choices=dict(named=dict(own=1, reversed=0)))
    assert all(r.decisions(nominal, pairs).values())
    nominal["vs_map_joint"]["low"] = 0.0
    outcome = r.decisions(nominal, pairs)
    assert not outcome["mechanism"] and outcome["application"] and not outcome["both"]


def test_two_questions():
    # Touching rectangles are allowed. Assign both requests and both with reversed targets.
    src = [
        dict(
            name="q" + str(j),
            ordinal=j,
            rgb="p",
            size=[20, 10],
            box=[j * 10, 0, 10 + j * 10, 10],
        )
        for j in (0, 1)
    ]
    views = [
        dict(
            views=dict(
                intact=dict(
                    maps={k: rec for k in r.COMPARE}, arms={k: rec for k in r.s.ARMS}
                )
            )
        )
        for rec in src
    ]
    ref = r.pairs(src, views, views, src[::-1])
    assert ref["n"] == 1
    assert ref["choices"]["named"] == dict(own=0, reversed=1)
    assert ref["choices"]["combined"] == dict(own=1, reversed=0)
    assert z.ratio(src[0]["box"], src[1]["box"]) == 0.0
    assert np.isclose(z.ratio([0, 0, 20, 10], src[0]["box"]), 0.5)
