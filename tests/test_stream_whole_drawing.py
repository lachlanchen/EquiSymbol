import pytest
import numpy as np
from research.emit_stream_whole_drawing import donors
from research.grade_stream_whole_drawing import comparison


def test_next_piece():
    assert donors([2, 0, 1, 0, 2]).tolist() == [2, 2, 3, 0, 1]
    with pytest.raises(ValueError):
        donors([0, 2])


def test_partial_credit_coverage_and_negatives():
    x = np.array([[3, 2, 2, 0, 1.8, 0, 0, 2.0], [2, 3, 2, 1, 1.2, 0.9, 0.0, 1.8]])
    a = comparison(x, True)
    b = comparison(x, False)
    assert np.isclose(a["soft_f1"]["brush"], 2.4 / 8)
    assert np.isclose(a["mean_on_all"], 1.2 / 5)
    assert np.isclose(a["mean_given_match"], 1.2 / 2)
    assert np.isclose(b["soft_f1"]["brush"], 0.6)
    assert not a["accepted"] and b["accepted"]
