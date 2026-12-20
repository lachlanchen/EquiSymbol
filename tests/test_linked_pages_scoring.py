import pytest

from research.linked_pages import scoring as g, messages as m


def rec(text, stop="stop"):
    return dict(
        text=text,
        valid=stop in ("stop", "close") and text is not None,
        visible=text,
        glyphs=0,
        stop=stop,
        feedback=[],
        size=0,
    )


def test_full_receipt_order_and_noncredit():
    refs = [{"1,099"}, {"122"}]

    def read(text):
        return g.judge(rec(text), refs)

    assert read("１,０９９\n１２２")["correct"]
    assert read("1.099\n122")["digits"] and not read("1.099\n122")["correct"]
    assert read("122\n1,099")["reversed"]
    assert not read("122\n1,099")["correct"]
    assert not read("1,099\n122\nNote")["correct"]
    assert read("1,099")["located"] == [True, False]
    assert not read("1,099")["correct"]
    assert not g.judge(rec("1,099\n122", "limit"), refs)["correct"]
    assert not g.judge(rec("1,099\n122"), [refs[0], set()])["digits"]
    assert read(None)["blank"]
    assert g.judge(rec("12"), [{"12"}])["correct"]


def fake(j, lang, refuse=False):
    packet = dict(id="A", card="x", glyph="y", image="z")
    case = dict(
        index=j,
        language=lang,
        pages=[packet, dict(packet, id="B")],
        section="pair",
        task="test",
        cluster="test/0",
    )
    outs = {arm: {} for arm in g.ARMS}
    for i, (x, v) in enumerate(m.DIRECTIONS):
        key = (f"{j}/{x}{v}", "inline")
        for arm in g.ARMS:
            rev = x ^ v if arm == "fork" and not refuse else x
            outs[arm][key] = rec("1\n2" if not rev else "2\n1")
    return g.score_row(case, {"A": ["1"], "B": ["2"]}, outs)


def test_crossed_perturbations_and_paired_resampling():
    a, b = fake(0, "en"), fake(1, "zh", True)
    result = g.table([a, b])
    assert result["arms"]["fork"]["fraction"] == 0.5
    assert result["arms"]["fork"]["equivariant"] == 1
    assert result["arms"]["predict"]["reversed"] == 4
    assert result["arms"]["predict"]["change_request"] == 0
    assert result["primary"]["fork-regular"]["lower"] == 0.5
    assert result["complete"]["fork-predict"]["lower"] == 0
    assert result["primary"]["fork-predict"]["n"] == 1
    assert result["arms"]["fork"]["all_in_family"] == 0
    with pytest.raises(ValueError):
        g.quartet([1, 2])


def test_no_promotion_without_retention():
    test = g.table([fake(0, "en")])
    results = {tag + "/pair": test for tag in ("validation", "test", "reading", "book")}
    stable = {k: dict(passed=False) for k in ("regular", "fork")}
    verdict = g.decision(results, stable)
    assert verdict["additional_prediction"]
    assert verdict["scope_limited"] == "fork"
    assert verdict["eligible_for_general_review"] is None
