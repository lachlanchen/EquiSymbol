import numpy as np
from research import (
    chronicle_camera_data as data,
    chronicle_camera_scores as capture,
    chronicle_camera_grade as grade,
)


def test_full_ink_fixed_capture_closure():
    a = data.printed("島")
    b = data.photo(a)
    assert b.width > 32 and b.height > 32 and b.digest != a.digest
    assert b.digest == data.photo(a).digest
    assert np.linalg.norm(data.tight(a)) > 0.99


def test_true_page_competition_and_ties():
    bank = np.array(
        [[0.8, 0.3], [0.9, 0.1], [0.6, 0.5], [0.2, 0.6], [0.1, 0.7], [0, 0.9], [-0.8, 0.9]], np.float32
    )
    queries = np.eye(2, dtype=np.float32)
    starts = np.array([0, 2, 3, 4, 5, 6])
    rec = capture.decide(bank, starts, queries)
    assert rec["top"][:, :2].tolist() == [[0, 1], [4, 5]]
    assert rec["source"].tolist() == [1, 5] and rec["value"][1] == 0
    roster = dict(board=[["w", "x"], ["y"], ["z"], ["q"], ["t"], ["u"]])
    results = list(grade.decisions(rec, -0.1, [dict(goal=0), dict(goal=4)], roster))
    assert results[0]["correct"] and results[0]["picture"] == "x"
    assert results[1]["tie"] and not results[1]["accepted"]


def test_strict_cut_calibrates_the_family_max():
    rows = [dict(calibration=True, family=i // 2, goal=None) for i in range(400)]
    values = np.arange(400)
    a = grade.cutoff(rows, values)
    assert a == dict(families=200, rank=196, threshold=391.0)
    b = grade.cutoff(rows[:60], values[:60])
    assert b["threshold"] is None
    x = grade.paired(np.ones((3, 2)))
    assert all(s == dict(rate=1.0, ci=[1.0, 1.0]) for s in x)


def test_whole_negative_unit():
    good = {k: False for k in grade.OUTCOMES}
    bad = dict(good, accepted=True, wrong=True)
    rows = [
        dict(family=ix // 2, grades={name: (bad if ix in (0, 1, 3) else good) for name in grade.METHODS})
        for ix in range(6)
    ]
    p = grade.aggregate(rows, interval=False, unknown=True)
    assert p["families"] == 3 and p["compact"]["totals"]["wrong"] == 2


def test_private_provenance_bound_to_the_optical_index():
    import pytest

    rows = [dict(head="c", addresses=["hash", None, None, None, None, None])]
    edition = [dict(head="c", slots=dict(oracle=dict(c="c", stage="oracle", source="old")))]
    data.attach_origins(rows, edition)
    assert rows[0]["slots"]["oracle"]["source"] == "old"
    with pytest.raises(ValueError):
        data.attach_origins(rows, [])
    with pytest.raises(ValueError):
        data.attach_origins(rows, [dict(head="d", slots=edition[0]["slots"])])
    with pytest.raises(ValueError):
        data.attach_origins(rows, [dict(head="c", slots={})])
    with pytest.raises(ValueError):
        data.attach_origins(
            rows, [dict(head="c", slots=dict(oracle=dict(c="c", stage="seal", source="old")))]
        )
