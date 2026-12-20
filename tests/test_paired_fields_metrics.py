import pytest
from research.paired_fields import metrics as m


def fake(a, b, ok=True):
    return dict(valid=ok, stop="stop" if ok else "cap", text=a + "\n" + b)


def test_field_error_orthogonality():
    x = m.keys([(["one"], ["two"]), (["三"], ["4", "four"])])
    v = m.VIEWS[0]

    def tag(*u):
        return m.decision(fake(*u), v, x)["error"]

    assert tag("one", "三") == "correct"
    assert tag("三", "ONE") == "order"
    assert tag("two", "４") == "field"
    assert tag("four", "two") == "both"
    assert tag("one", "三", False) == "cap"
    assert tag("one", "one") == "repeat"
    assert tag("one", "4") == "one"
    assert tag("one,", "4") == "other"
    assert tag("one", "") == "layout"


def test_ambiguous_gold_is_retained():
    x = m.keys([(["a"], ["b"]), (["x"], ["b"])])
    v = m.VIEWS[0]
    assert not m.unambiguous(x)
    assert m.decision(fake("a", "x"), v, x)["both"]
    assert m.decision(fake("b", "b"), v, x)["error"] == "overlap"
    with pytest.raises(ValueError):
        m.eight([fake("a", "x")], x)
