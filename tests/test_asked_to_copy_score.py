import numpy as np
from research.asked_to_copy import grade as g


def test_interaction_is_difference_of_paired_effects():
    def question(flag):
        return dict(
            exact=flag,
            literal=False,
            contains=True,
            shape=1,
            valid=True,
            visible=1,
            stop="close",
            seconds=1,
            decisions=2,
            f1=0.875,
        )

    def trial(w):
        return dict(
            ok=w,
            both=w,
            neither=True,
            photo=[question(w)] * 2,
            exchanged=[question(False)] * 2,
        )

    items = []
    for i in range(4):
        items.append(
            dict(
                key=str(i),
                conditions={a: trial(i <= j) for j, a in enumerate(g.ARMS)},
                joint=i == 0,
                region_pair=i < 3,
            )
        )
    recap = g.compare(4, np.random.default_rng(0).integers(0, 4, (10000, 4)), items)
    assert recap["joint"] == 1 and recap["quotation"] == 3
    assert recap["contrasts"]["interaction"]["delta"] == 0
    assert recap["contrasts"]["matched_short"]["delta"] == 0.25
    assert recap["arms"]["base"]["photo"]["longer_answers"] == 6
    assert recap["arms"]["write_short"]["photo"]["both"] == 4
