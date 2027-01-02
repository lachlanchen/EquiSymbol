import pytest
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Glyph, Folio
from research.number_binding import panel, score


def question(k, a):
    return dict(id=k, question="Which " + k + "?", answers=[dict(text=a)])


def fixture():
    return next(
        panel.options(
            "Town",
            "North 51 east 134",
            [question("east", "134"), question("north", "51")],
        )
    )


def test_complete_digits():
    assert panel.mention("North 100", question("north", "10")) is None
    assert panel.mention("North 31 South 31", question("south", "31")) is None
    assert not list(
        panel.options(
            "X", "Site 17 East 12", [question("q17", "12"), question("s", "17")]
        )
    )


def test_order_and_width():
    a = fixture()
    assert a["same"] and not a["equal"]
    assert panel.exchange(a) == "North 134 east 51"


def test_two_needed():
    rec = fixture()
    items = {
        (5, kind, i, "quick"): dict(ok=True, answer=text, error=False)
        for kind, pair in (("original", ["134", "51"]), ("edited", ["51", "１３４"]))
        for i, text in enumerate(pair)
    }
    assert score.check(rec, items, "quick", 5)["all_four"] == 1
    items[5, "original", 1, "quick"]["answer"] = "134"
    d = score.check(rec, items, "quick", 5)
    assert (
        d["both"] == d["all_four"] == 0
        and d["repeated"] == 1
        and d["original"] == d["switched"] == 1
    )
    items[5, "original", 0, "quick"].update(ok=False)
    assert score.check(rec, items, "quick", 5)["refused"] == 1


def test_same_offsets_both_planes():
    marks = [Glyph(1, 1, bytes((j, 2, 3, 255))) for j in range(3)]
    p = PairedStrip(Folio(tuple(marks)), Folio(tuple(marks[::-1])))
    assert score.recover(p, p.select(1, 3))["both"]
    a = PairedStrip(p.select(0, 1).original, p.select(2, 3).reading)
    assert score.recover(p, a) == dict(original=True, proposal=True, both=False)


def test_pair_sampling():
    e = dict(both=1, digit_pair=1, all_four=1)
    m = {k: 0 for k in e}
    s = score.summary([dict(title=str(i), quick=m, answer=e) for i in range(30)])
    assert s["effects"]["both"]["lower"] == 1
    with pytest.raises(AssertionError):
        score.summary([dict(title="t", quick=m, answer=e)] * 2)
