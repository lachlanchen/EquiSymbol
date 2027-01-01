import numpy as np
from research.local_glance.centres import partition, han


def test_edges_and_multiple():
    pts = [(i, 1, c) for i, c in enumerate("日月汉，泉大小明")]
    boxes = np.array(
        [
            [0, 0, 1, 2],
            [1, 0, 2, 2],
            [2, 0, 4, 2],
            [4, 0, 5, 2],
            [4, 0, 5, 2],
            [6, 0, 7, 2],
            [7, 0, 8, 2],
            [9, 0, 10, 2],
        ]
    )
    t = partition(pts, boxes, ["日", None, "汉", "泉", "泉", "水", "明", "目"])
    assert t["completed_han"] == 7
    assert t["exact"] == 2
    assert all(
        t[k] == 1
        for k in ("other", "unidentified", "absent", "shared", "overlap", "empty")
    )
    assert han("𠮷") and not han("A") and not han("。")


def test_dropped_line():
    t = partition([(1, 1, "長")], np.empty((0, 4)), [])
    assert t["absent"] == 1 and not t["cuts"]
