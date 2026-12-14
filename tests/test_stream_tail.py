from copy import deepcopy
import pytest
from research.grade_stream_tail import decide
from research.reserve_stream_tail import places


def test_tail_is_rare_first_without_duplicates():
    text = "耳a字b123456789ab一二三ab字字!c尾"
    mask = places(text, "rank", set(map(ord, "耳字尾一")))
    assert mask == sorted(set(mask))
    assert (
        len(mask) == 16 and 0 not in mask and len(text) - 1 not in mask and text.index("!") not in mask
    )
    assert [text[i] for i in mask if text[i] in "一字"] == list("字一字字")


def test_tail_separate():
    levels = dict(all_images=True, outside=False, rare_vs_dense=True, ideograph_vs_dense=True)
    previous = dict(parameters={"dense": 19}, decision={"checks": levels})
    small = dict(
        parameters={"dense": 19}, checks={**levels, "outside_spread": True, "rare_vs_dense": False}
    )
    targeted = dict(
        parameters={"dense": 19},
        checks={**levels, "outside_spread": True, "outside": True, "ideograph_vs_dense": False},
    )
    pair = dict(natural=small, targeted=targeted)
    assert decide(previous, pair)["eligible"]
    for k, f in (
        ("natural", "ideograph_vs_dense"),
        ("targeted", "outside_spread"),
        ("targeted", "outside"),
        ("targeted", "rare_vs_dense"),
    ):
        changed = deepcopy(pair)
        changed[k]["checks"][f] = False
        assert not decide(previous, changed)["eligible"]
    changed = deepcopy(previous)
    changed["decision"]["checks"]["rare_vs_dense"] = False
    assert not decide(changed, pair)["eligible"]
    small["parameters"]["dense"] -= 1
    with pytest.raises(AssertionError):
        decide(previous, pair)
