from types import SimpleNamespace
from unittest.mock import patch
import pytest

from research.paper_view import grade, verify, metrics
from research.paper_view.study import ARMS, QUESTIONS
from equisymbol.visual_dialogue import paper_view as v


def test_project_corners_round_out_and_split(monkeypatch):
    corners = [(0, 0, 1024, 672), (16, 11, 780, 110)]
    page = [SimpleNamespace(box=b) for b in corners]
    large = (10, 0, 7201, 6192)
    shape = (1024, 672)
    boxes = [
        list(cell)
        for source in corners
        for cell in v.bands(v.project(source, shape, large))
    ]
    assert boxes == verify.rects(large, shape, page)
    assert boxes[0][3] == boxes[1][1]
    assert len(boxes) == 3


def test_printed_centres_and_unmeasured_mark():
    r = metrics.geometry(
        (18, 20),
        (4, 3, 15, 19),
        [[0, 3, 6, 6], [6, 3, 13, 19], [9, 17, 9, 17], [16, 18, 28, 28]],
        [[0, 0, 8, 8], [4, 2, 12, 13], [0, 12, 12, 14], [1, 19, 11, 20]],
    )
    assert r == dict(
        printed_area=18 + 112 + 4,
        retained_area=6 + 112,
        complete_boxes=1,
        centres=1,
        valid_boxes=3,
        excluded_boxes=1,
        cuts=4,
        on_box=3,
    )
    assert metrics.geometry((2, 2), (0, 0, 2, 2), [], [(0, 0, 2, 2)])["on_box"] == 0


def sample():
    return dict(
        positions=710,
        prepared=0.3,
        write_s=0.55,
        total=0.85,
        joules=1.4,
        answers={
            k: dict(record=dict(text=t, stop="close", feedback=[0, 1]))
            for k, t in zip(QUESTIONS, ["JUN. 17", "７.00"])
        },
    )


def test_scores_preserve_punctuation_and_cap():
    fake = sample()
    labels = {"date": "jun.    17", "total": "7.00"}
    a = metrics.metrics(fake, labels)
    assert a["both"] and not a["same"] and not a["caps"]
    assert not metrics.metrics(fake, dict(labels, date="jun 17"))["both"]
    fake["answers"]["total"]["record"]["stop"] = "cap"
    b = metrics.metrics(fake, labels)
    assert b["date"] and not b["both"] and b["caps"] == 1
    assert not metrics.metrics(fake, dict(labels, date=None))["date"]


def test_camera_decision_requires_both_comparisons():
    labels = {"date": "jun. 17", "total": "7.00"}
    r = sample()
    win = metrics.metrics(r, labels)
    lose = metrics.metrics(r, dict(labels, date="March 17"))
    rows = [
        dict(
            changed=i < 42,
            overlap=i < 8,
            missing=False,
            reused=False,
            scores={
                a: dict(
                    win if i < 42 and a in ("paper", "light") else lose,
                    positions=j,
                    seconds=j * 0.0003,
                )
                for a, (_, j) in ARMS.items()
            },
            boxes={a: dict(count=4) for a in ARMS},
        )
        for i in range(358)
    ]
    report = metrics.aggregate(rows)
    assert report["all"]["paper"]["minus"]["full"]["gains"] == 42
    assert report["novel"]["n"] == 350
    assert report["decision"]["saving"] and report["decision"]["recommend"]
    rows[0]["reused"] = True
    with pytest.raises(ValueError):
        metrics.aggregate(rows)


def test_early_failure_prevents_annotations():
    with patch.object(grade, "bind", side_effect=ValueError), patch.object(
        grade, "annotations"
    ) as labels:
        with pytest.raises(ValueError):
            list(grade.grade("bad", "still closed"))
        labels.assert_not_called()
