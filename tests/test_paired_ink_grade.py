import numpy as np
from research.paired_ink import grade as m


def reply(*runs, complete=True):
    return dict(
        stop="complete" if complete else "unresolved",
        packet="glyphs" if complete else None,
        runs=list(runs),
    )


def test_presence_and_addresses():
    labels = ["金文", "小篆"]
    mapping = {0: 1, 1: 0}
    pic = dict(kind="drawing", address=1)
    original = dict(kind="label", address=1)
    typed = dict(kind="type", address=1, text="金文", cells=2)

    def ok(a, b, kind):
        return m.assess(reply(a, b), ("drawing", kind), [0], labels, mapping)["exact"]

    assert ok(pic, original, "label") and ok(pic, typed, "type")
    assert not ok(pic, dict(original, address=0), "label")
    assert not ok(pic, original, "type")
    assert not ok(pic, dict(typed, text="小篆"), "type")
    assert not ok(typed, pic, "type")
    assert not ok(dict(pic, address=0), typed, "type")
    assert ok(pic, dict(typed, address=0), "type")
    for stop in (True, False):
        absent = m.assess(
            reply(complete=stop), ("type", "drawing"), [], labels, mapping
        )
        assert absent["exact"] == stop


def test_unambiguous():
    r = dict(boxes=[[4, 10, 14, 20], [8, 25, 18, 35]])
    camera = dict(
        items=[dict(original=dict(box=r["boxes"][i])) for i in (0, 1, 1)], turns=0
    )
    assert m.align(r, camera, (20, 36)) == ({0: 0}, 2)
    camera["items"].pop()
    assert m.align(r, camera, (20, 36)) == ({0: 0, 1: 1}, 0)


def test_all_controls():
    rows = []
    for i in range(64):
        qs = []
        for q in m.questions.panel(i):
            arms = {arm: {"exact": arm != "shift"} for arm in m.seal.ARMS}
            qs.append(
                dict(
                    **q,
                    arms=arms,
                    targets=[0],
                    active=True,
                    predicted_units=list(q["order"]),
                    requested_units=q["order"],
                    expected_location=0,
                    predicted_location=0,
                )
            )
        rows.append(dict(book=m.d.BOOKS[i // 32], queries=qs))
    z = m.compare(rows)
    assert z["mixed"] == dict(
        gains=512, losses=0, n=512, difference=1.0, interval=[1.0, 1.0]
    )
    assert z["relation"]["gains"] == 256 and z["retention"]["n"] == 384
    assert np.array_equal(z["retention"]["interval"], [0.0, 0.0])
    assert all(
        r["instructions"] and r["flipped"] for r in m.pair(rows[0]["queries"], "mixed")
    )
