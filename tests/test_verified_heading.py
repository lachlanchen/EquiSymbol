"""Synthetic checks independent of the pictured book families."""

from PIL import Image
import pytest
from equisymbol.visual_dialogue import ink, verify_name as m
from research.verified_heading import grade as g


@pytest.mark.parametrize(
    "name,other", [("summers", "s"), ("光", "走"), ("火車站", "車")]
)
@pytest.mark.parametrize("face", [False, True])
def test_visual_proposal(name, other, face):
    im = ink.compose(ink.typeset("(" + name + ")", serif=face))
    known = m.choose(im, name, True, other)
    assert known.route == "generated" and known.score > 0.99 and known.checked
    assert m.choose(im, "machinery", True, other).route == "point"
    assert m.choose(im, name, False, other).route == "point"
    assert not m.choose(im, name, True, name).checked
    assert not m.choose(im, None, False, None).checked


def test_control():
    white = Image.new("RGB", (64, 64), "white")
    assert m.choose(white, "abc", True, "b").route == "point"
    assert m.evidence(white, "\n") is None
    assert m.choose(white, "unknown", True, None) == m.Evidence("generated")
    assert (
        m.choose(Image.new("RGBA", (61, 61), (0, 0, 0, 0)), "a", True, "b").route
        == "point"
    )


def test_family_bootstrap():
    def family(x):
        return {
            "turns": [
                {
                    "arms": {
                        "verified": {"complete": True},
                        "point": {"complete": j >= x},
                    }
                }
                for j in range(4)
            ]
        }

    stats = g.paired([family(1), family(4)], "point")
    assert (
        stats["low"] == 0.25
        and stats["high"] == 1
        and stats["gain"] == 5
        and stats["mean"] == 0.625
    )
    z = g.paired([family(0)] * 4, "point")
    assert z["low"] == z["high"] == 0
