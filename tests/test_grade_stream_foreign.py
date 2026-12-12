import pytest
from research.grade_stream_foreign import paired, VARIANTS, transitions


def r(group, lang, direct, other):
    scores = {k: {"whole": direct if k == "direct" else other} for k in VARIANTS}
    return dict(cluster=group, lang=lang, scores=scores)


def test_resample_assignment_is_shared_across_languages():
    rows = []
    for i in range(4):
        rows.extend([r(i, "zh", i % 2 == 0, i % 2 == 1), r(i, "en", i % 2 == 1, i % 2 == 0)])
    out = paired(rows, "handles", True)
    assert out["groups"] == 4 and out["interval"] == [0, 0] and out["delta"] == 0
    assert out["by_language"]["en"]["gains"] == out["by_language"]["zh"]["losses"] == 2


def test_equal_languages_and_replace_empty_draw():
    rows = [r(1, "en", True, False)] * 5 + [r(2, "zh", False, True)]
    a = paired(rows, "hidden", True, draws=200)
    assert a["replaced"] > 0 and a["interval"] == [0, 0] and a["delta"] == 0
    b = paired(rows, "hidden", False, draws=200)
    assert b["delta"] == pytest.approx(4 / 6)
    with pytest.raises(ValueError):
        paired(rows[:-1], "hidden", True)


def test_two_positions_wanted_in_the_same_response():
    items = []
    for i in range(2):
        entry = r(1, "en", True, bool(i))
        for s in entry["scores"].values():
            s.update(surface=str(i), pictures=True)
        items.append(dict(**entry, group="a", target=str(i), variant="part" + str(i)))
    p = transitions(items, "part0", "part1")
    assert p["arms"]["direct"]["both"] == 1 and p["arms"]["native"]["both"] == 0
    assert p["arms"]["native"]["both_pictures"] == 1 and p["arms"]["handles"]["changed"] == 1
