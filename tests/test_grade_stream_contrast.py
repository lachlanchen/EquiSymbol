from random import Random
import pytest
from research.emit_stream_contrast import VIEWS, optimize
from research.grade_stream_contrast import ARMS, replay, bootstrap


def test_calibration_replay():
    g = Random(12138)
    for _ in range(20):
        rows = []
        boxes = [[i, 1, i + 2, 4] for i in range(6)]
        for v in VIEWS:
            for i in range(16):
                goal = g.sample(boxes, 3) if i >= 10 else []
                pred = [
                    dict(box=g.choice(boxes), probability=g.randint(0, 10) / 10)
                    for _ in range(g.randint(0, 8))
                ]
                rows.append(dict(view=v, gold=goal, marks=pred))
        assert replay(rows) == optimize(rows)


def test_equal_resampling_weight_per_book_and_gains():
    rows = []
    for n in range(3):
        for pos in (False, True):
            arms = {}
            for k, v in enumerate(ARMS):
                success = v == "contrast" and pos
                arms[v] = dict(
                    pred=int(success),
                    tp=int(success),
                    fp=0,
                    fn=int(pos and not success),
                    clean=int(success),
                    exact_order=bool(success or not pos),
                )
            rows.append(dict(group=str(n), arms=arms, has=pos, total=int(pos)))
    a, _ = bootstrap(rows)
    assert a["gains"]["baseline"] == [3, 0] and a["paired"]["next"] == [1, 1]
    with pytest.raises(ValueError):
        bootstrap(rows[:-1])
