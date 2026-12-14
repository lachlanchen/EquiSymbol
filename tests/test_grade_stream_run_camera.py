from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
from PIL import Image
import pytest
from research import grade_stream_run_camera as grade, emit_stream_run_camera as collector
from radial import stream_run_camera as cam
from radial.stream_folio import png


def test_ink_ratios_are_inclusive():
    m = np.ones((1, 100), dtype=bool)
    gold = [(0, 0, 50, 1), (50, 0, 100, 1)]
    assert grade.measure(m, gold, gold)["perfect"]
    p = grade.measure(m, gold, [(0, 0, 49, 1), (49, 0, 100, 1)])
    assert p["complete"] and not p["perfect"]
    assert not grade.measure(m, gold, [(0, 0, 48, 1), (48, 0, 100, 1)])["complete"]
    assert not grade.measure(m, gold, [None, (50, 0, 100, 1)])["complete"]
    assert not grade.measure(m, gold, list(reversed(gold)))["complete"]
    assert not grade.measure(m * False, gold, gold)["complete"]
    assert not grade.measure(m, gold, [])["count"]


def test_matched_groups_and_orientation():
    q = [
        dict(
            source="a",
            family=str(i),
            vertical=v,
            scores={"new": {"complete": v}, "old": {"complete": not v}},
        )
        for i in range(8)
        for v in (False, True)
    ]
    summary = grade.compare(q)
    assert summary["ci"] == [0.0, 0.0] and summary["gains"] == summary["losses"] == 8
    with pytest.raises(AssertionError):
        grade.compare(q[:-1])


@pytest.mark.parametrize("horizontal", [True, False])
def test_actual_frame_replay_including_alpha(horizontal):
    rng = np.random.default_rng(8127)
    x = rng.integers(0, 255, (48, 100, 4), dtype=np.uint8)
    x[:5, :, 3] = 0
    if not horizontal:
        x = x.transpose(1, 0, 2)
    im = Image.fromarray(x)
    raw = png(im)

    class Part:
        digest = "test"
        threshold = 0.88

        def plan(self, im):
            return cam.Plan(int(not horizontal), 2, 0.98, (50,))

    base = cam.Capture(SimpleNamespace(weight_sha="test", threshold=0.8, probability=lambda x: 0.0), 19)
    io = BytesIO()
    with ZipFile(io, "w") as z:
        row = collector.observation(cam.RunInput(base, Part()), raw, z, im)
        assert row["length"] == 2
    with ZipFile(io, "r") as z:
        collector.verify_frames(row, z, im)
        bad = Image.new("RGBA", im.size)
        with pytest.raises(AssertionError):
            collector.verify_frames(row, z, bad)
    gold = dict(vertical=not horizontal, boxes=row["boxes"])
    baseline = collector.aspect(im.size)
    output = dict(source="example", new=row, old=row, aspect=baseline, equal=row["boxes"])
    q = grade.grade(gold, output, im)
    assert q["scores"]["new"]["perfect"] and q["orientation"]
    assert q["scores"]["aspect"]["perfect"]
