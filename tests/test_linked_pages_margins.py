from itertools import product
import numpy as np
from research.linked_pages import margins as m


def test_exhaustive_sufficient_necessary_and_additive_cases():
    for x in product(range(-2, 3), repeat=4):
        a, b, c, d = x
        y = m.signs(x, [0] * 4)
        assert y["strict"] == (a > 0 and b < 0 and c < 0 and d > 0)
        assert y["right"] + y["wrong"] + y["ties"] == 4
        assert m.signs([a + c, a + d, b + c, b + d], [0] * 4)["interaction"] == 0


def test_third_address_wins_despite_contrast():
    top = np.full((4, m.readout.surface.SIZE), -1, dtype=np.float32)
    top[:, 17] = 2
    top[[0, 3], 0] = 1
    top[[1, 2], 1] = 1
    view = m.metrics(top, [0, 1], [17] * 4, False)
    assert view["strict"] and not view["first_four"] and view["other_wins"]
    top[:, 17] = -1
    outcome = m.metrics(top, [0, 1], [0, 1, 1, 0], False)
    assert outcome["pooled"] and outcome["unique_first"] and outcome["lost_later"]
    assert not outcome["complete"]
