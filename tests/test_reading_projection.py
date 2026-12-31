from copy import deepcopy

import pytest

from research.visible_page import projection as p


def test_projection_positions_and_displaced(monkeypatch):
    roster, labels = [], []
    proposal = {"marks": 3}
    for i in range(2):
        arms = {}
        for arm in p.s.ARM:
            layer = (
                proposal
                if arm in (("exchanged",) if i else ("both", "glyphs"))
                else None
            )
            arms[arm] = dict(image=None if arm == "glyphs" else str(i), layer=layer)
        view = dict(
            render=str(i),
            page=dict(
                counts={} if i else dict(named=1, unknown=1),
                status="observed" if not i else "scan",
                positions=0 if i else 2,
            ),
            ink=None if i else dict(marks=2, unidentified=2),
            layer=dict(proposal=None if i else proposal, masked=0),
        )
        roster.append(dict(ordinal=i, arms=arms, donor=1 - i, view=view))
        item = dict(
            parsed=True,
            computes=False,
            traced=True,
            value=True,
            unit=not i,
            exact=not i,
            terms=1,
            located=1,
        )
        labels.append(
            dict(ordinal=i, readings={a: item for a in p.s.ARM}, source=str(i))
        )
    metric = dict(
        counts=dict(exact=1, value=2, terms=2, located=2),
        calculation_correct=0,
        traced_correct=1,
    )
    monkeypatch.setattr(
        p.c, "consume", lambda k, pin: labels if pin == "label" else roster
    )

    def tally():
        return p.counts(
            dict(n=2, rows="label", models={a: metric for a in p.s.ARM}),
            dict(replies="reply"),
        )

    tab = tally()
    assert (
        tab["by_input"]["limited"]["pages"] == 1
        and tab["by_input"]["no_layer"]["pages"] == 1
    )
    assert tab["by_arm"]["glyphs"]["wrong_unit"] == 1
    assert tab["by_arm"]["expression"]["wrong_despite_trace"] == 1
    roster[0]["arms"]["exchanged"]["layer"] = deepcopy(proposal)
    with pytest.raises(AssertionError):
        tally()
