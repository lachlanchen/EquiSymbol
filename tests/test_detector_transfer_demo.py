"""A repeated price can be spelled correctly at the wrong address."""

from research.detector_transfer.demo import observation, inside, exposed


def test_distinct_occurrences():
    true = observation("total", "13,000", "complete", (953, 696, 1068, 732))
    electronic = observation("total", "13,000", "complete", (959, 752, 1080, 782))
    assert true["right_place"] and true["exact"] and not true["payment"]
    assert (
        not electronic["right_place"] and electronic["exact"] and electronic["payment"]
    )
    assert not observation("total", "13000", "complete", (953, 696, 1068, 732))["exact"]
    partial = observation("tax", None, "incomplete", (970, 860, 1100, 895))
    assert partial["right_place"] and not partial["exact"]


def test_whole_crop_boundary():
    assert exposed((160, 452, 1160, 932))
    assert not exposed((159, 452, 1160, 932))
    assert not exposed((160, 452, 1161, 932))
    assert not exposed(None)
    assert not exposed((167, 500, 153, 501))
    assert inside((936, 700, 938, 720), (937, 687, 1082, 741))
    assert not inside((1071, 700, 1093, 720), (937, 687, 1082, 741))
    assert not inside(None, (937, 687, 1082, 741))


def test_absence_and_ungraded():
    assert observation("cash", "?", "absent", None)["exact"]
    assert not observation("tax", "?", "absent", None)["exact"]
    assert (
        observation("subtotal", "12545", "complete", (169, 567, 300, 600))["exact"]
        is None
    )
    assert observation("tax", "?", "absent", None)["right_place"] is False
    assert observation("cash", "?", "absent", None)["right_place"] is None
