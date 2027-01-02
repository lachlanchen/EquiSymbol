"""Small, independently enumerable procedure-recovery problems."""

from fractions import Fraction as F
from itertools import product
import pytest

from research.written_numbers import procedure as p


def trace(s):
    return p.observe({"stop": "eos", "text": s})


def test_visible_tree():
    text = "-(+1,200-3)/.5= -2394;200+((-2394))= -2194|-2194"
    rows = trace(text)
    assert rows[0].shape == ("n", "u+", "n", "-", "u-", "n", "/")
    assert rows[0].operands == (1200, 3, F(1, 2)) and rows[1].result == -2194
    assert rows[1].shape == ("n", "n", "u-", "+")
    assert not trace("9/0=1|1")
    assert not trace("3=2|2")
    assert not trace("7=7|3")
    assert not trace("6=6.5 | 6.5")
    assert not p.observe(dict(stop="cap", text=text))


def test_previous_results_and_literals():
    # A variable immediate result and a fixed multiplicative factor.
    def row(x):
        return (F(x),), trace(f"{x}+1={x+1};{x+1}*3={3*(x+1)}|{3*(x+1)}")

    examples = [row(j) for j in (3, 5, 8)]
    ok, r = p.predict(examples, (F(12),))
    assert ok == "success" and r == row(12)[1]
    status, rules = p.infer(examples)
    assert status == "ready" and rules[1].options == ((-1,), (F(3),))
    assert p.predict(examples, None)[0] == "missing"
    assert p.predict(examples, ())[0] == "width"
    assert p.predict([row(3), row(3), row(3)], (4,))[0] == "constant"
    assert p.predict([(x, None) for x, _ in examples], (4,))[0] == "inconsistent"


def test_ambiguous_even_with_common_result():
    # In the first three examples the first two quantities coincide.
    # The extra term multiplies one of these by zero.
    xs = [((F(x), F(x)), trace(f"{x}*0+{x}={x}|{x}")) for x in (4, 5, 6)]
    assert p.predict(xs, (F(5), F(9)))[0] == "ambiguous"
    # A choice between a fixed literal and the second column can make
    # operands ambiguous even when both computations must give 9.
    xs = [((F(x), F(7)), trace(f"7*0+{x}={x}|{x}")) for x in (4, 5, 6)]
    assert p.predict(xs, (F(9), F(8)))[0] == "ambiguous"
    assert p.predict(xs, (F(9), F(7)))[0] == "success"


def test_no_assignment_and_division():
    ys = [((F(j),), trace(f"12/{j}={12//j}|{12//j}")) for j in (1, 2, 3)]
    assert p.predict(ys, (F(0),))[0] == "undefined"
    assert p.predict([((x + 2,), r) for (x,), r in ys], (F(0),))[0] == "unsupported"
    ys[1] = ((F(2),), trace("12-2=10|10"))
    assert p.predict(ys, (F(0),))[0] == "structure"
    with pytest.raises(ValueError):
        p.Parser("3#").trace()


def test_all_bounded_replays():
    # Training inputs are (x,x,2,(x+2),d). Left sides contain x+2 and
    # the first result divided by d. The first three examples use d=2.
    # Enumerate each choice without consulting the procedure compiler.
    three = [
        (
            tuple(map(F, (x, x, 2, x + 2, 2))),
            trace(f"{x}+2={x+2};{x+2}/2={(x+2)//2}|{(x+2)//2}"),
        )
        for x in (4, 6, 8)
    ]
    assert p.infer(three)[0] == "ready"
    trials = 0
    for given in product(range(4), repeat=5):
        a, b, c, d, e = map(F, given)
        records = set()
        for x, y in product((a, b), (c, e, F(2))):
            for z, w in product((d, x + y), (c, e, F(2))):
                records.add((x, y, x + y, z, w, z / w if w else None))
                trials += 1
        expected = len(records) == 1 and next(iter(records))[-1] is not None
        state, value = p.predict(three, (a, b, c, d, e))
        assert (state == "success") == expected
        if expected:
            assert (
                *value[0].operands,
                value[0].result,
                *value[1].operands,
                value[1].result,
            ) == next(iter(records))
    assert trials == 36864
