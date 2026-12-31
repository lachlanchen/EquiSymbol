import numpy as np
from research.unread_print import study as s, grade, check


def sources():
    return [
        dict(
            page=str(i),
            group=k,
            screen=k != "photo",
            q="q",
            reverse="r",
            rq="r",
            dark_ink=i % 2 == 0,
        )
        for i, k in enumerate(["en-news"] * 5 + ["photo"] * 2 + ["zh-news"])
    ]


def test_same_color_even_when_final_odd():
    x = sources()
    assert [s.donor(x, i) for i in range(8)] == [2, 3, 4, 1, 0, 6, 5, None]
    planned = list(s.plan(x))
    assert len(planned) == 37
    assert all(v[4] == "r" for v in planned if v[2] == "reversed")


def test_weight():
    x = sources()
    d = []
    table = []
    for i, v in enumerate(x):
        a = {
            "switch": {"exact": int(i % 3 > 0)},
            "general": {"exact": int(i % 2 == 0)},
            "native": {"exact": int(i == 1)},
        }
        if i != 7:
            a["exchanged"] = {"exact": int(i == 4)}
        d.append(dict(group=v["group"], arms=a))
        table.append(
            [a["switch"]["exact"] - a[k]["exact"] if k in a else 2 for k in grade.DIFF]
        )
    original = grade.intervals(d)
    assert original["general"]["n"] == 8 and original["exchanged"]["n"] == 7
    for key, n, gap, bounds in check.uncertainty(
        [z["group"] for z in x], grade.DIFF, np.array(table)
    ):
        assert original[key]["estimate"] == gap and n == original[key]["n"]
        np.testing.assert_allclose(bounds, original[key]["limits"])


def test_photos_no_reversal_or_joins():
    records = [dict(page="a", group="m", q="Test?", screen=False)]
    assert list(s.plan(records)) == [
        (0, k, "original", "a", "Test?") for k in ("native", "general", "switch")
    ]


def test_normalization():
    assert check.normal("Ｗ é 茶") == "wé茶"
    assert check.normal(None) == ""
