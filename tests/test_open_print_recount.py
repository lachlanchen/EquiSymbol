"""Calibration-independent tests of paired costs, empty slots and matching."""

from itertools import product
import numpy as np
from rapidfuzz.distance import Levenshtein
from research import check_stream_open_print as check
from research import grade_stream_open_print as grade
from research.grade_stream_inline import count


def test_distance():
    strings = ["".join(x) for i in range(4) for x in product("a𡚾\ufffc\n", repeat=i)]
    for a in strings:
        for b in strings:
            assert check.edit(a, b) == Levenshtein.distance(a, b)


def test_pairing():
    for m in product([0, 1], repeat=9):
        allowed = np.array(m).reshape(3, 3)
        assert count(allowed) == len(check.maximum(allowed))


def test_shape():
    x = np.full((36, 36), 255, np.uint8)
    x[1:9, 3:15] = 0
    x[20:29, 12:21] = 0
    truth = dict(ink=[[3, 1, 15, 9], [12, 20, 21, 29]], boxes=[[0, 0, 18, 13], [11, 19, 23, 33]])
    route = [dict(box=[0, 0, 16, 14]), dict(box=[11, 14, 32, 31])]
    for marks, expected in [
        (route, 2),
        (route[::-1], 2),
        (route[:1], 1),
        ([], 0),
        (route + [dict(box=[0, 11, 4, 13])], 2),
    ]:
        observed = grade.pictures(x, truth["ink"], marks)
        check.inspect(x < 180, truth, marks, observed)
        assert len(observed["clean"]) == expected
        assert observed["in_order"] == (marks == route)


def test_visible_object_has_cost():
    raw = dict(key="a", id=8, projection={}, camera="", large="", scalar_unbroken="")
    ref = dict(id=8, key="a", kind="clean", group="z", source_id="b", text="ab")
    for k in grade.run.CONDITIONS:
        raw["projection"][k] = dict(spelling=["a", None], origins=[0, 1], marks=[dict(position=1)])
    r = grade.grade(raw, ref, None)
    assert r["arms"]["hold"] == dict(edits=1, exact=False, predicted=2, pictures=1)
