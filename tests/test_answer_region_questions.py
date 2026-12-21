import pytest
from research.answer_region.questions import partition, properties


def trial():
    train = [dict(rgb="a", print="B")]
    val = [dict(rgb="b", print="B", ordinal=0), dict(rgb="c", print="A", ordinal=1)]
    m = [dict(image=x["rgb"], ordinal=x["ordinal"]) for x in val]
    return train, val, m


def test_membership_not_photograph():
    t, v, m = trial()
    g = partition(t, v, m)
    assert g["new"] == [("A", m[1])]
    assert g["repeated"] == [("B", m[0])]
    t[0]["rgb"] = "c"
    with pytest.raises(ValueError):
        partition(t, v, m)
    with pytest.raises(ValueError):
        partition([], v, m[::-1])


def test_values():
    assert properties(
        dict(
            localization={"intact": {"paired": dict(both=False, iou=0.5, product=0.1)}},
            credit={"intact": dict(primary=0.2)},
        )
    ) == dict(answer=0.2, iou=0.5, product=0.1, both=0.0)
