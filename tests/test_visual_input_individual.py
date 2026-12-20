from research.visual_input import check


def test_visible_changes():
    p = check.x.edits(
        "1f20ebc3810c0c9ec7d8f0326d041bb28407205350f9f6ab6e9d4e478a0874b9"
    )
    assert len(p) == 4
    for (x, y), (a, b) in zip(p, check.EXPECTED, strict=True):
        assert a in x.spelling() and b in y.spelling()
        assert check.r.restore(y.assets()) == y


def test_stop_and_feedback_match():
    r = dict(
        packet="a",
        marks="b",
        visible="c",
        feedback=1,
        decisions=2,
        stop="closed",
        request="m",
        positions=5,
        lexical=True,
    )
    assert check.same([r, r])
    for k in r:
        assert not check.same([r, dict(r, **{k: None})])
