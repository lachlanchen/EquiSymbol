"""Controls at the optical boundary use no learned state."""

import numpy as np
import pytest

from radial import paired_ink as pair
from radial.stream_glance_cpu import Observation, layout


def obs():
    # The third question picture is identical to the first midpoint but
    # does not belong to its class. The fourth has an exact passage match.
    pics = np.array([[x] * 256 for x in (0.25, 0.125, 0.5, 0.3125, 0.75, 0.375)], "f")
    ids = np.array([0, 0, 1, 2, 3, 4, 5, 4, 3], "i4")
    return Observation(pics, ids, 5, layout(ids, 5))


def test_sequence():
    u = obs()
    match = {0: 4, 1: 5}
    v = pair.prepare(u, match)
    assert v.index is u.index
    np.testing.assert_array_equal(v.pictures[:, 0], [0.5, 0.25, 0.5, 0.3125, 0.5, 0.25])
    np.testing.assert_array_equal(v.margins[:, 8], [1, 1, 1, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(v.margins[:, :8], u.margins[:, :8])
    np.testing.assert_array_equal(v.margins, pair.prepare(u, match, "links").margins)
    np.testing.assert_array_equal(pair.prepare(v, match).pictures, v.pictures)
    np.testing.assert_array_equal(u.pictures, obs().pictures)
    np.testing.assert_array_equal(u.margins, obs().margins)
    assert pair.prepare(u, match, "raw") is u
    assert pair.prepare(u, {}) is u


def test_orientations():
    u = obs()
    match = {0: 4, 1: 5}
    a = pair.prepare(u, match, "question").pictures
    b = pair.prepare(u, match, "passage").pictures
    np.testing.assert_array_equal(a[:, 0], [0.25, 0.125, 0.5, 0.3125, 0.25, 0.125])
    np.testing.assert_array_equal(b[:, 0], [0.75, 0.375, 0.5, 0.3125, 0.75, 0.375])
    np.testing.assert_array_equal((a + b) / 2, pair.prepare(u, match).pictures)
    np.testing.assert_array_equal(
        pair.prepare(u, match, "rotated").pictures, pair.prepare(u, {0: 5, 1: 4}).pictures
    )


@pytest.mark.parametrize("bad", [{0: 4, 1: 4}, {4: 0}, {3: 5}, {1: 3}, {1: 6}])
def test_invalid_quotient(bad):
    with pytest.raises(ValueError):
        pair.prepare(obs(), bad)


def test_no_script(tmp_path):
    p = tmp_path / "edition"
    p.write_text('<script type="application/json" id="pack">{"arms":{"more":{"data":"MQ=="}}}</script>')
    with pytest.raises(ValueError, match="parameters"):
        pair.Paper(path=p)
