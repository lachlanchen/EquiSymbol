import pytest
from research.printed_variants import assess as a


def sample(x, y, z="stop"):
    return {
        (v, m): dict(text=t, stop=z, visible=t)
        for v, t in zip(a.s.VIEWS, (x, y))
        for m in a.s.ALL
    }


@pytest.mark.parametrize(
    "x,y,reason",
    [
        ("3", "3", "visible"),
        ("á", "a\u0301", "nfc"),
        ("A", "A\n", "edges"),
        ("c  1", "c 1", "spaces"),
        ("aB", "AB", "letters"),
        ("1.0", "10", None),
        ("m²", "m2", None),
        ("п", "П", None),
        (" ", " ", None),
    ],
)
def test_which_level(x, y, reason):
    sel, _, first = a.choose(sample(x, y))
    from research.printed_variants.recount import independent

    second, _, tag = independent(sample(x, y))
    assert second == sel and tag == first
    assert first == reason
    assert sel["letters"] == (
        None
        if reason is None
        else (a.P, "ink")
        if reason == "visible"
        else (a.T, "original")
    )


def test_failed_and_distinct_ink():
    assert a.choose(sample("yes", "yes", "cap"))[2] is None
    tab = sample("one", "one")
    for (v, m), reply in tab.items():
        reply["visible"] = v
    assert a.choose(tab)[2] == "text"


def test_never_rewrite_on_expansion():
    row = sample("IBM", "IBM")
    row[a.T, "original"].update(text="ibm", visible="ibm")
    sel, groups, first = a.choose(row)
    assert first == "visible"
    assert len(groups["letters"]) == 6
    assert sel["letters"] == sel["visible"] == (a.P, "ink")
    assert sel["mixed"] == (a.T, "original")
    assert row[sel["letters"]]["text"] == "IBM"
