"""The visible A or B and two stored differences must agree."""

from base64 import b64encode
import pytest
from equisymbol.visual_dialogue import reading
from research.when_to_read.browser import action_of


@pytest.mark.parametrize(
    "early,last,expected", [(3.0, 4.0, "B"), (3.0, 3.0, "B"), (3.0, 2.0, "A")]
)
def test_verify_display(early, last, expected):
    opened = expected == "A"
    rec = dict(
        letter=expected,
        action="book" if opened else "ordinary",
        margin=(early - last) / 2,
        book_first=[early, 0],
        book_last=[last, 0],
        stream=b64encode(reading.take(expected).assets()["glyphs.eqg"]).decode(),
    )
    inp = dict(mode="illustrate" if opened else "ask", trace=dict(reference_action=rec))
    assert action_of(inp)["letter"] == expected
    rec["margin"] += 1
    with pytest.raises(AssertionError):
        action_of(inp)
    rec["margin"] -= 1
    rec["stream"] = b64encode(
        reading.take("B" if opened else "A").assets()["glyphs.eqg"]
    ).decode()
    with pytest.raises(AssertionError):
        action_of(inp)


def test_misses_are_not_direct_choices():
    assert action_of({"mode": "illustrate", "trace": {"status": "title_absent"}}) == {}
