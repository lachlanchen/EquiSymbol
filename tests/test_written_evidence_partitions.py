import numpy as np
import pytest

from research.written_evidence import partitions as p


def test_compound_risk_ambiguous_features():
    # Some positions have identical features while locations differ.
    t = np.eye(4)
    h = np.array([[0, 0], [1, 1], [0, 0], [1, 1]], float)
    costs, gains, delta = p.refinement(
        [[0] * 4, [0, 1, 0, 1], range(4)], np.full(4, 0.25), t, h
    )
    np.testing.assert_allclose(costs, [[np.log(4), 0.25], [np.log(2), 0], [0, 0]])
    np.testing.assert_allclose(gains, [[np.log(2), 0.25], [np.log(2), 0]])
    assert delta < 1e-14
    with pytest.raises(ValueError, match="Nonnested"):
        p.refinement([[0, 1, 0, 1], [0, 0, 1, 1]], np.full(4, 0.25), t, h)


def test_piece_identity_cannot_disambiguate_repetition():
    def question(q, mode, sites, words):
        return dict(
            key=5,
            id=q,
            mode=mode,
            locations=[[(i, 1)] for i in sites],
            y=words + [9],
            student=dict(planes=[dict(n=3)]),
        )

    rows = [
        question(j, mode, *pair)
        for j, pair in enumerate([([0, 1], [2, 2]), ([2], [3])])
        for mode in ("photo", "typed")
    ]
    score = p.page(rows, np.eye(3))
    assert score["content"] == 6 and score["repeated"] == 2 and score["unique"] == 2
    np.testing.assert_allclose(
        np.array(score["gains"])[:, 0], [np.log(2), 0, np.log(2) / 2]
    )
    rows[1]["y"][0] = 4
    with pytest.raises(ValueError, match="modalities"):
        p.page(rows, np.eye(3))
