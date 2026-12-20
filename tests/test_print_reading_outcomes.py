"""Test robust scores on complete pairs of independent presentations."""

import pytest

from research.print_reading import evaluate as e


def observation(k, v, correct, choice):
    outcomes = {
        a: dict(
            hit=a in correct,
            working=False,
            fallback=None,
            loose=a in correct,
            stop="close",
            valid=True,
        )
        for a in (*e.q.VIEWS, e.TYPED)
    }
    outcomes[e.CHOICE] = outcomes[choice]
    return dict(id=k, view=e.frames.VIEWS[v], scores=outcomes, decision=choice)


def test_adapting_to_the_page_can_beat_a_constant_method():
    rows = [
        observation(1, 0, {"marks", "typed"}, "marks"),
        observation(1, 1, {"photo", "typed"}, "photo"),
        observation(2, 0, {"marks", "photo"}, "marks"),
        observation(2, 1, {"marks"}, "marks"),
        observation(3, 0, {"together"}, "marks"),
        observation(3, 1, {"together"}, "together"),
    ]
    _, part = e.paired(rows)
    assert part["best_fixed"] == 1
    assert part["possible_one_choice_per_stem"] == 2
    assert part["possible_per_image"] == 3
    assert part["exact"][e.CHOICE] == 2
    assert part["exact"][e.TYPED] == 1
    assert part["paired"]["choice-photo"]["gains"] == 2
    first = e.within(rows[::2], "problem")
    assert first["possible"] == 3
    assert first["metrics"]["choice"]["hit"] == 2
    assert e.paired(rows)[1] == part
    with pytest.raises(AssertionError):
        e.paired(rows[:-1])
    with pytest.raises(AssertionError):
        e.paired([rows[1], rows[0]])


def test_frozen_choice_and_keyboard_have_no_access_to_results():
    a = observation("a", 0, {"photo", "typed"}, "marks")
    b = observation("a", 1, {"photo"}, "marks")
    with pytest.raises(AssertionError):
        e.paired([a, b])
    a["scores"]["choice"] = a["scores"]["photo"]
    with pytest.raises(AssertionError):
        e.within([a, b], "problem")


def test_no_joint_inference_from_better_single_margins():
    a = [{0, 1, 2}, {2, 3, 4}]
    b = [{1, 4}, {1, 4}]
    rows = [
        observation(
            i,
            j,
            {k for k, success in [("marks", a[j]), ("photo", b[j])] if i in success},
            "marks",
        )
        for i in range(5)
        for j in range(2)
    ]
    for j in range(2):
        tally = e.within(rows[j::2], "problem")["metrics"]
        assert tally["marks"]["hit"] > tally["photo"]["hit"]
    score = e.paired(rows)[1]["exact"]
    assert score["marks"] == 1 and score["photo"] == 2
