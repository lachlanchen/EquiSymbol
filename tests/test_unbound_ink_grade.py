"""Small enrollment fixture with distinct unconditional location denominators."""

import pytest
from research.unbound_ink import grade as g, recount, seal, scale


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


def test_calibration_fixture():
    z = []
    for i in range(658):
        z.append(
            dict(
                order=i,
                group=i % 2,
                position=i,
                target=i if i <= 99 else -1,
                scores=dict.fromkeys(g.u.COMPONENTS, float(i)),
            )
        )
    levels, detail = scale.levels(z)
    assert levels["peak"] == [6.0, 7.0] and detail["peak"][1]["below"] == 3
    with pytest.raises(AssertionError):
        scale.levels(z[:-1])


def test_invalid_read():
    error = dict(failure="width", detected=1000)
    seal.valid(error, None, None, 0, {})
    x = g.outcomes(error, None, None, [])
    assert not any(g.stats.indicators(a)["declined"] for a in x.values())
    with pytest.raises(AssertionError):
        seal.valid(error | dict(choices={}), None, None, 0, {})
