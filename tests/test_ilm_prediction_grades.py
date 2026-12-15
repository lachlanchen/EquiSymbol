import pytest
import numpy as np
from research import grade_ilm_prediction as grade


def test_paired_articles_without_replicating_the_seeds():
    out = grade.assess(
        [8, 1, 1],
        {"test": [[1, 1, 1], [0, 1, 0], [0, 0, 0]], "base": [[0, 0, 0], [1, 0, 1], [0, 1, 0]]},
        [("test", "base")],
        1000,
    )
    c = out["tests"]["test-base"]
    assert out["articles"] == 2 and out["n"] == 3
    assert c["gains"] == [1, 2, 1] and c["losses"] == [1, 1, 1]
    assert c["net_gains"] == 1 and c["net_losses"] == 2
    assert c["mean"] == pytest.approx(1 / 9)
    assert np.allclose(c["ci"], [-1 / 3, 1])


def test_different_erased_ink_is_legal_only_for_the_question():
    good = {
        k: dict(exact=k.startswith("effect"), left=3 if k.startswith("effect") else 1, right=9)
        for k in grade.run.NAMES
    }
    bad = {k: dict(exact=False, left=1, right=9) for k in grade.run.NAMES}
    base = dict(
        uid=1,
        article="a",
        sizes=[5, 31],
        p_pixels="first",
        q_pixels="question",
        arms=good,
        view="original",
    )
    erased = base | dict(q_pixels="white", arms=bad, view="erased")
    stats = grade.pair([base], [erased], 11)
    assert stats["by_seed"]["detached.stable_error"] == [1] * 3
    assert stats["by_seed"]["effect.lost"] == [1] * 3
    assert stats["tests"]["effect.intact-effect.changed"]["ci"] == [1, 1]
    with pytest.raises(AssertionError):
        grade.pair([base], [erased | dict(p_pixels="other")], 11)
    with pytest.raises(AssertionError):
        grade.pair([base], [erased | dict(view="alternate")], 11)


def test_decision_cannot_trade_a_lost_language_for_others():
    def fixture(low):
        cases = {
            k: dict(ci=[low, 0.1])
            for k in [
                "effect-whole",
                "effect-displaced",
                "effect-same",
                "effect-detached",
                "effect.intact-effect.changed",
            ]
        }
        return dict(tests=cases)

    metrics = {k: fixture(0.01) for k in [grade.DR, grade.ZH, grade.EN, "mixed/mixed/en"]}
    pairs = {
        k: fixture(0.01) for k in [grade.DR_BOTH, grade.FORMS, "extra/erased/en", "extra/erased/zh"]
    }
    assert grade.criteria(metrics, pairs)["qualifies"]
    metrics[grade.EN] = fixture(-0.03)
    assert not grade.criteria(metrics, pairs)["qualifies"]
