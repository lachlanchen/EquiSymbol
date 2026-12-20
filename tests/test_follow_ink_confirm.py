import numpy as np
import pytest
from research.follow_ink.confirm import derive, validate, vectors


def test_width_is_a_visual_choice_but_normalized_credit():
    assert derive(dict(text=" ２ ", stop="close"), "2") == dict(
        valid=True, literal=False, exact=True
    )
    assert not derive(dict(text="答", stop="limit"), "答")["exact"]
    assert not derive(dict(text=None, stop="close"), "答")["valid"]


def test_credited_after_exchange_disqualifies_the_pair():
    flags = vectors([1, 1, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0])
    assert flags["primary"].tolist() == [False, True, False]
    assert flags["typed"].tolist() == [False, True, True]


def test_direction_is_part_of_the_recount():
    samples = np.array([0.5, 0.25, 0.75])
    record = dict(delta=0.5, ci=[0.2625, 0.7375], gains=1, losses=0)
    validate(samples, record, np.array([1, 0]))
    with pytest.raises(ArithmeticError):
        validate(samples, record, np.array([-1, 0]))
