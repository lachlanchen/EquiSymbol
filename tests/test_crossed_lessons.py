"""No held files or pretrained weights are used in these checks."""

from collections import Counter
import pytest
from research.crossed_lessons import course as q, population as sample


def pair():
    return [
        dict(
            id="a",
            source="wiki",
            whole="Who wrote the song on TV?",
            first="The TV program is Blue Moon.",
            second="Blue Moon features songs by Lisa and Lisa.",
            entity="Blue Moon",
            final="Lisa",
            relation="songwriter",
            titles=["TV", "Blue Moon"],
        ),
        dict(
            id="b",
            source="wiki",
            whole="Who composed for this opera?",
            first="The opera was January.",
            second="January is by Roberto.",
            entity="January",
            final="Roberto",
            relation="songwriter",
            titles=["Opera", "January"],
        ),
    ]


def test_fields_and_sites():
    cases = pair()
    packs = q.variations(cases)
    assert len(packs[q.ALONE]) == 4
    plain, new = packs[q.TOGETHER], packs[q.CROSSED]
    assert len({r["id"] for rows in packs.values() for r in rows}) == 8
    assert len(new[0]["sites"]) == 2
    assert len(new[1]["contrast"]) == 2
    assert len(plain[0]["question"]) != len(new[0]["question"])
    for j, z in enumerate(new):
        assert z["question"] == cases[j]["entity"] + " " + cases[1 - j]["whole"]
        assert {k: v for k, v in z.items() if k not in ("id", "question")} == {
            k: v for k, v in plain[j].items() if k not in ("id", "question")
        }
        assert all(z["passage"][a:b] == cases[j]["final"] for a, b in z["sites"])
        assert z["contrast"] == new[1 - j]["sites"]
        assert all(z["passage"][a:b] == cases[1 - j]["final"] for a, b in z["contrast"])


@pytest.mark.parametrize("field", ["final", "entity"])
@pytest.mark.parametrize("j", [0, 1])
def test_both_directions_screened(field, j):
    cases = pair()
    cases[j]["whole"] += " " + cases[1 - j][field].upper()
    assert not sample.permit(cases)
    with pytest.raises(ValueError):
        q.variations(cases)


def test_filter_order_and_titles():
    cases = pair()
    seen = Counter()
    assert sample.inventory([cases]) == set(
        map(sample.select.norm, ("TV", "Blue Moon", "Opera", "January"))
    )
    assert list(sample.checked_pairs(cases, {"a"}, seen)) == cases[1:]
    assert seen == {"id": 1}
    cases[1]["relation"] = "performance"
    with pytest.raises(ValueError):
        q.variations(cases)
