"""Small enrollment fixture with distinct unconditional location denominators."""

import pytest
from research.parallel_vacancy import grade as g, recount


def item(i, j, kind):
    neg = bool(j)
    obs = {}
    for k in g.ARMS:
        propose = (i % 5 != 0 if k in g.COMPACT else i % 3 != 0) and not neg
        accept = k in ("every", "deep") or i % 2 == int(neg)
        obs[k] = dict(exact=propose, spelled=propose, accepted=accept, failure=None)
    return dict(
        id=f"{kind}{i}/{j}",
        kind=kind,
        language="en",
        passage=str(i),
        group=f"g{i}",
        answers=dict(clean=obs, jpeg=obs),
        domain="opinion",
        overlap=dict(train=False),
        absent=neg,
        visual_group=i % 2,
    )


def test_location_denominators():
    rows = [
        item(i, j, part)
        for part in ("dev", "retention")
        for i in range(15)
        for j in (0, 1)
    ]
    obj = g.assess(rows, "en", reps=100)
    assert obj["pairs"] == 15
    results = obj["intervals"]["clean"]["methods"]
    assert results["transport"]["retention"]["value"] == 5 / 10
    assert results["compact"]["retention"]["value"] == 6 / 12
    assert max(recount.answers_for(rows, "en", obj, 100)) <= 1.0e-12
    obj["intervals"]["clean"]["methods"]["transport"]["locations"] += 1
    with pytest.raises(AssertionError):
        recount.answers_for(rows, "en", obj, 100)


def test_separated_criteria():
    rows = [item(i, j, "transfer") for i in range(30) for j in (0, 1)]
    for row in rows:
        v = row["answers"]["clean"]
        v["natural"]["accepted"] = True
        v["parallel"]["accepted"] = v["matched"]["accepted"] = not row["absent"]
    check = g.assess(rows, "transfer", reps=100)
    assert check["translated"] == {"clean": True, "paired": True}
    assert check["paired_loss"] == {"clean": False, "paired": False}
    assert max(recount.answers_for(rows, "transfer", check, 100)) <= 1.0e-12
    a = check["intervals"]["clean"]["translated_minus_natural"]
    a["utility"]["value"] += 0.1
    with pytest.raises(AssertionError):
        recount.answers_for(rows, "transfer", check, 100)
