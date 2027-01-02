from research.mixed_quotes import grade, check
import numpy as np


def test_exact_word():
    out = dict(
        packet="a",
        quote="b",
        status="answer",
        interval=[0, 10],
        stop="eos",
        text="A B\n ff",
    )
    assert grade.success(out, {"answer": "ＡBﬀ"}, False, None, {}) == (True, False)
    for key, value in (
        ("text", "ab ff"),
        ("quote", None),
        ("stop", "limit"),
        ("status", "declined"),
        ("text", "\ufffc"),
    ):
        assert not grade.success(
            dict(out, **{key: value}), {"answer": "ＡBﬀ"}, False, None, {}
        )[0]


def test_ink_by_candidate_and_exact_crop():
    rows = dict(
        boxes=[dict(rect=(1, 2, 3, 4), key="a"), dict(rect=(4, 5, 6, 7), key="b")],
        positions=[17, 28],
    )
    label = dict(ink=rows["boxes"][1:], mark=0, printing=0)
    slot = grade.true_position(label, rows)
    assert slot == 1
    out = dict(
        packet="a",
        quote="a",
        status="answer",
        interval=[28, 29],
        stop="eos",
        glyphs=1,
        text="\ufffc",
    )
    for mode in ("eos", "single_selection"):
        v = dict(out, stop=mode)
        assert grade.success(v, label, True, slot, rows) == (True, True)
        assert check.hit(label, rows, {"j": 0}, v)
    for key, value in (("packet", "b"), ("interval", [17, 18]), ("stop", "limit")):
        assert grade.success(dict(out, **{key: value}), label, True, slot, rows) == (
            False,
            False,
        )


def test_paired_articles():
    ids = [5, 82, 5, 12, 27, 27, 27, 18]
    x = np.random.default_rng(4).integers(-1, 2, size=(8, 3))
    result = grade.cluster(ids, x)
    compare = check.recount(ids, x)
    for i, k in enumerate(grade.COMPARISONS):
        np.testing.assert_allclose(result[k]["interval"], compare[i], atol=1e-12)


def test_word_floor():
    r = dict(
        paired={k: dict(interval=[0.01, 0.2]) for k in grade.COMPARISONS},
        arms=dict(
            change=dict(words=dict(exact=338, n=676), drawing=dict(exact=338, n=676)),
            writer=dict(words=dict(exact=371)),
        ),
    )
    assert grade.decide(r, True)["recommend"]
    assert not grade.decide(r, False)["recommend"]
    r["arms"]["writer"]["words"]["exact"] += 1
    assert not grade.decide(r, True)["recommend"]
