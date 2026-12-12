from copy import deepcopy
import math
from research.emit_stream_contrast import VIEWS, optimize


def mock():
    rows = []
    for k in VIEWS:
        rows.append(dict(view=k, gold=[[2, 3, 5, 7]], marks=[dict(box=[2, 3, 5, 7], probability=0.8)]))
        rows.append(dict(view=k, gold=[], marks=[dict(box=[3, 4, 6, 7], probability=0.6)]))
    return rows


def test_one_threshold_all_layouts_and_never_split_a_tie():
    a = mock()
    v = optimize(a)
    assert v["mean"] == 1 and v["threshold"] == 0.8 and v["alarm_pages"] == 0
    a[-1]["marks"][0]["probability"] = 0.8
    b = optimize(a)
    assert b["mean"] == 0 and b["threshold"] == math.nextafter(1, 2)
    a[0]["marks"][0]["probability"] = 0.9
    assert optimize(a)["threshold"] == 0.9


def test_augmenting_path_used_before_selecting_mean():
    a = mock()
    first = a[0]
    first["gold"] = [[0, 0, 2, 3], [2, 0, 4, 3]]
    first["marks"] = [dict(box=[0, 0, 4, 3], probability=0.93), dict(box=[0, 0, 2, 3], probability=0.72)]
    initial = deepcopy(a)
    r = optimize(a)
    assert r["mean"] == 1 and r["threshold"] == 0.72
    assert r["counts"]["flow"]["tp"] == 2 and a == initial
