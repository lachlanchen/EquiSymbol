import numpy as np
import pytest
from research import check_small_canvas as audit
from research import reserve_stream_page_fill as source


def calls(probs):
    return [{"calls": {"hidden": {"logp": np.log(p).tolist()}}} for p in probs]


def test_pairs_count_whole_gaps_and_weight_sources():
    kinds = [*audit.trial.ARMS, "original"]
    v = {k: np.zeros((3, 4, 8), dtype=bool) for k in kinds}
    v["shift"][0, 0, :] = True
    v["shift"][1, 0, :] = True
    v["fixed"][2, 0, :] = True
    strata = np.array([source.source.GROUPS[i] for i in (0, 0, 1)])
    result = audit.compare(v, strata)
    assert len(result) == 7
    r = result["shift-fixed"]
    assert r["gains"] == 16 and r["losses"] == 8
    assert r["lower"] == r["upper"] == pytest.approx(1 / 3)
    assert r["first_gain"] == [0, 0] and r["first_loss"] == [2, 0]
    with pytest.raises(ValueError):
        audit.compare(v, np.array(["?"] * 3))


def test_missing_at_any_position_blocks_entire_name():
    x = np.ones((1, 16))
    x[0, 4] = 0.799
    x[0, 5] = 0.8
    got = audit.letters(calls(x), np.zeros_like(x, dtype=bool), np.zeros((1, 8), bool))
    assert got["site"]["offered"] == 15
    assert got["gap"]["offered"] == 7 and got["gap"]["wrong"] == 7
    assert got["gap"]["error"] == 1
    got = audit.letters(calls(x * 0.1), np.zeros_like(x, dtype=bool), np.ones((1, 8), bool))
    assert got["gap"]["error"] is None


def test_offer_and_recognition_are_joint_requirements():
    def row(cover, error):
        return dict(names=dict(gap=dict(cover=cover, error=error)))

    figures = dict(
        comparison={
            "shift-" + k: dict(lower=bound)
            for k, bound in zip(["original", "paper", "reverse"], [-0.01999, 0.01, 0.01], strict=True)
        },
        models=dict(shift=row(0.5, 0.04), original=row(0.5, 0.04)),
    )
    assert not audit.decision(dict(a=figures))["qualified"]
    reports = dict(a=figures, b=figures)
    assert audit.decision(reports)["qualified"]
    for rate, error in ((0.449, 0.0), (0.5, 0.051), (0.5, None)):
        figures["models"]["shift"] = row(rate, error)
        assert not audit.decision(reports)["qualified"]
    figures["models"]["shift"] = row(0.5, 0.0)
    figures["comparison"]["shift-original"]["lower"] = -0.02
    assert not audit.decision(reports)["qualified"]
