import itertools
from research.linked_pages import messages as m


def test_orders_interact_and_do_not_reveal_inputs():
    for language, task in itertools.product(["en", "zh"], ["train", "reading", "book"]):
        for r in range(2):
            seen = {m.direction(task, language, r, k) for k in range(16)}
            assert len(seen) == 16
            assert m.direction(task, language, r) not in seen
            assert m.direction(task, language, r) != m.direction(task, language, 1 - r)
    assert [m.ordered(["A", "B"], a, b)[0] for a, b in m.DIRECTIONS] == list("ABBA")


def test_complete_total_or_no_credit():
    def f(x):
        return m.readable_total(dict(gt_parse=dict(total=x)))

    assert f([{"total_price": ["1,549.00"]}]) == "1,549.00"
    assert f({"total_price": ["123", "456"]}) is None
    assert f([{"total_price": "1"}] * 2) is None
    assert f(None) is None
    assert f({}) is None
    assert f({"total_price": 23}) is None
    assert f({"total_price": "  "}) is None


def test_two_visible_lines():
    assert m.lines("\nＡ\n\n  Rp.  ２３０ \r\n") == ["a", "rp. 230"]
    assert m.digits("Rp. １２,٣") == "123"
    assert len(m.lines("x,y")) == 1
    assert len(m.lines("x\ny\nsubtotal")) == 3
