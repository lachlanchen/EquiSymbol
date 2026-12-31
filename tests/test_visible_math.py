from fractions import Fraction
import pytest
from equisymbol import visible_math as m


def test_associativity_exactness_and_trace():
    assert m.parse("(3 - 1) * 10 / 2 + 10 / 5 / 2 - 1 | none").value == 10
    x = m.parse("(2,501.20−2,100)÷2,100×100 | percent")
    assert x.value == Fraction("401.2") / 21
    v = x.record({"2100": [{"box": [0, 1, 2, 3]}]})
    assert (
        v["rounded"] == "19.1" and v["operands"][2]["count"] == 1 and not v["traced"]
    )
    assert m.parse("0 - (-42,271) | THOUSAND").value == 42271
    assert m.parse("1 / (1/3) - 3 - -0.2 | none").value == Fraction("0.2")
    assert m.show(Fraction("-0.005")) == "-0.01" and m.show(Fraction("0.004999")) == "0"
    assert m.parse("−1,330 | Million", literal=True).value == -1330
    assert m.parse("-.25|none").value == Fraction(-1, 4)


@pytest.mark.parametrize(
    "text",
    [
        "nan | none",
        "50% | percent",
        "1,00 | thousand",
        "1.2.3 | none",
        "123 456 | none",
        "1|none|none",
        " |none",
        "1 + | billion",
        "1 2+3 | percent",
        "1//3 | none",
        "12**4 | none",
        "1/(1-1) | million",
        "42 | units",
        "42+ (2 | none",
        "7 | none\n4",
        "1 +\n2 | none",
        "a+b|none",
        "2(34)|none",
        "1#|none",
        "(1)+1.) | none",
        "1" * 35 + "|none",
        "(" * 13 + "1" + ")" * 13 + "|none",
        "2+" * 24 + "2|none",
    ],
)
def test_invalid(text):
    with pytest.raises(ValueError):
        m.parse(text)


def test_literal_and_rounding_are_separate():
    with pytest.raises(ValueError):
        m.parse("1 + 2 | million", literal=True)
    assert m.show(m.parse("-8/3 | none").value) == "-2.67"
