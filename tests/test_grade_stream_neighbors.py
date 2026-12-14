from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image
import pytest
import torch

from research import emit_stream_neighbors as capture
from research import grade_stream_neighbors as grade
from research import replay_stream_neighbors as replay


class Stamps(torch.nn.Module):
    """Fixed optical positives on a grid. No fitted model."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.ones(()))

    def forward(self, p):
        # Every occupied site votes for the actual edges of its rectangle.
        ink = p[:, 0] > 0.1
        x = (ink.float() - 0.5) * 40

        def before(mask, axis):
            shape = [1, 1, 1]
            shape[axis] = mask.shape[axis]
            loc = torch.arange(mask.shape[axis], dtype=torch.float).view(shape)
            return loc - (loc * (~mask)).cummax(axis)[0] - 1

        left, top = (before(ink, j) for j in (2, 1))
        right, bottom = (before(ink.flip(j), j).flip(j) + 1 for j in (2, 1))
        d = torch.stack([left, top, right, bottom], 1).clamp_min(0.1)
        score = x[:, 2::4, 2::4]
        return score, score, d[:, :, 2::4, 2::4]


def example():
    a = np.full((48, 1667), 255, dtype="u1")
    rects = []
    for x in [11, 33, 750, 779, 1626]:
        a[12:32, x : x + 20] = 0
        a[14:17, x + 4 : x + 9] = 180
        rects.append([x, 12, x + 20, 32])
    return Image.fromarray(a), dict(ink=rects, boxes=rects)


def test_full_stream():
    pic, gt = example()
    _, joint = capture.language()
    probe = capture.Instrument(Stamps(), 0.16)
    binary = BytesIO()
    raw = BytesIO()
    with ZipFile(binary, "w") as z:
        response = capture.archive(probe, pic, joint, z, raw, set(), True)
    r = json.loads(json.dumps(response))
    with ZipFile(binary) as z:
        result = grade.verify_crops(joint, z, pic, r, probe.threshold)
        assert len(result) == r["images"] == len(gt["boxes"])
        r["marks"][0]["rgba"] = "changed"
        with pytest.raises(AssertionError):
            grade.verify_crops(joint, z, pic, r, probe.threshold)
    sites = np.frombuffer(raw.getvalue(), dtype="<f4").reshape(-1, 7)
    assert len(sites) >= 25 * len(result)
    assert all(any((x < s[0] < u and y < s[1] < v) for s in sites) for x, y, u, v in result)
    t = grade.grade(pic, gt, r, result, sites, probe.threshold)
    assert t["exact"] and t["inorder"]
    assert replay.proof(pic, gt["ink"], result, t, False) == 0
    assert [replay.tighten(pic, b) for b in result] == [tuple(p) for p in gt["ink"]]


def test_below_cut_and_negative_alarm():
    pic, gt = example()
    probe = capture.Instrument(Stamps(), 1.0)
    marks, sites, pre = probe.collect(pic)
    saved = dict(images=0, elapsed=0.0, pooled=pre, proposed=[[*m.box, 0.1] for m in marks])
    reported = grade.grade(pic, gt, saved, [], sites, 0.9)
    assert not reported["exact"] and not reported["clean"]
    assert {d["stage"] for d in reported["where"]} == {"below_cut"}
    alarm = grade.grade(pic, dict(ink=[], boxes=[]), saved, [marks[0].box], sites, 0.9)
    assert alarm["proposed"] == 1 and not alarm["exact"]


def test_resampling_and_first_encounter():
    rows = []
    for i in range(12):
        results = {}
        for a, n in zip(capture.CONDITIONS, [0, 1, 2], strict=True):
            results[a] = dict(
                hit=list(range(n)),
                clean=list(range(n)),
                exact=n == 2,
                inorder=n == 2,
                dynamic=n,
                proposed=n,
                where=[dict(stage="returned" if j < n else "below_cut") for j in range(2)],
                elapsed=0.01,
            )
        rows.append(
            dict(group=str(i // 2), close=[True, True], bitmap=["one", f"repeat{i//4}"], arms=results)
        )
    res = grade.summarize(rows, True)
    assert res["adjacent_minus"]["spaced"]["close"]["bounds"] == [0.5, 0.5]
    assert res["changes"]["spaced_close"]["gain"] == 12 and res["files"] == 6
    assert res["arms"]["spaced"]["unique_recall"] == 0.25
    assert res["arms"]["adjacent"]["unique_recall"] == 1.0
    assert res["arms"]["adjacent"]["alarm_rate"] is None
    table = {r["group"]: np.array([4, 0, 2, 4], dtype="i8") for r in rows}
    assert replay.gates(table) == ({"parent": [1.0, 1.0], "spaced": [0.5, 0.5]}, 10000)
