from research import grade_stream_individual as g
import pytest


def test_unlisted_labels_and_identical_shapes_are_counted():
    entries = [
        dict(
            codepoint=c,
            expected=k,
            in_bank=k == 1,
            ambiguous=z,
            readings={"field": [2, 0.95, 1], "print": [2, 0.5, 0], "hands": [v, 0.7, 1.5]},
        )
        for c, k, z, v in [(97, 1, True, 1), (97, 1, False, 1), (98, 2, True, 1), (104234, -1, False, 0)]
    ]
    hit = g.score(entries)
    assert hit["hands"]["accuracy"] == 0.5
    assert hit["hands"]["balanced_accuracy"] == pytest.approx(1 / 3)
    assert hit["covered"] == 3 and hit["trained"] == 2 and hit["types"] == 3 and hit["all"] == 4
    assert hit["changes"]["print"] == dict(gain=2, loss=1)
    assert hit["field"]["high_probability_correct"] == 1 and hit["print"]["ties"] == 4
    entries[0]["readings"]["hands"][0] = 34840
    with pytest.raises(AssertionError):
        g.score(entries)
