"""Keep three unedited whole answers apart and preserve the intervention."""

from research.print_reading import collect as r, learn, closure
import pytest


def unit(text, stop="close"):
    return {"record": {"text": text, "stop": stop, "visible": "xyz", "valid": True}}


def test_complete_number():
    assert learn.assess("en", unit("It costs\n1,024.00"), "1024")["working"]
    assert not learn.assess("zh", unit("1,024", "cap"), "1024")["hit"]
    assert not learn.assess("science", unit("B."), "B")["hit"]
    assert learn.assess("science", unit("B."), "B")["loose"]
    assert not learn.assess("zh", unit("18元"), "18")["hit"]
    assert learn.assess("zh", unit("答案\n５"), "5")["hit"]


def sample(view):
    return dict(
        i=2,
        id="aa",
        group="examples",
        split="test",
        limit=12,
        marks="123",
        frame="456",
        eye={"size": [10, 20]},
        view=view,
    )


def test_three_controls_get_the_same_question():
    obs = [sample(view) for view in ("plain", "second")]
    groups = {}
    for arm in (*r.q.VIEWS, r.TYPED):
        data = [r.identify(row, arm) for batch in r.plan(obs, arm) for row in batch]
        assert all("marks" not in row and row["transcript"] == "123" for row in data)
        groups[arm] = list(map(closure.key, data))
    assert groups["photo"] == groups["marks"] == groups["together"]
    assert groups["typed"] == [("aa", "typed")]
    with pytest.raises(ValueError):
        r.locations("fit", "typed")
