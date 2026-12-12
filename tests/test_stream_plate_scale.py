import numpy as np
from PIL import Image
import pytest
import torch
from radial.stream_plate_scale import needs_detail, candidates, stage, Detail, backed
from radial.stream_locator import Spot
from research.choose_stream_plate_scale import policies, select, ranks


def test_detail():
    dots = [Spot((50 + 10 * i, 10, 58 + 10 * i, 20), 0.2) for i in range(14)]
    assert not needs_detail((1024, 256), dots)
    assert needs_detail((1025, 512), dots[:4])
    assert not needs_detail((1536, 512), dots[:3])
    assert needs_detail((600, 2300), [])
    assert len(list(policies())) == 239
    with pytest.raises(ValueError):
        Detail((1234,), 0.5, True)


def test_nearby_peak():
    dots = [
        Spot((1, 1, 11, 11), 0.45),
        Spot((31, 1, 41, 11), 0.22),
        Spot((105, 210, 115, 220), 0.50),
        Spot((161, 200, 171, 210), 0.3),
    ]
    assert backed(dots).tolist() == [0.22, 0.22, 0.5, 0.0]
    assert len(Detail((1024,), 0.20, True).apply({1024: dots})) == 3
    v = list(ranks([dots[0].box], dots, backed(dots), [0.20, 0.30]))
    assert np.array_equal(v, [[1, 3, 1], [1, 1, 0]])
    assert backed([]).size == 0


def test_size_choice():
    a = dict(original={"f1": 0.8}, pixels=0, score=0.7, threshold=0.275, paired=False, scales=[])
    b = {**a, "pixels": 12, "score": 0.8, "scales": [1024]}
    c = {**a, "pixels": 13, "score": 0.802}
    d = {**a, "original": {"f1": 0.78}, "pixels": 16, "score": 0.9}
    assert select([a, b, c, d]) == b


class Plane(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = x.new_full((1, 1, x.shape[-2] // 4, x.shape[-1] // 4), -10.0, dtype=torch.float32)
        z[0, 0, 10, 8] = 6.0
        return z, x.new_full((1, 4, *z.shape[2:]), 10.0, dtype=torch.float32), z


def test_prediction_roundtrip():
    pic = Image.new("L", (2051, 2500), 200)
    p, geo = stage(pic, 1024)
    assert p.width % 16 == p.height % 16 == 0 and geo[-2:] == pic.size
    spots = candidates(Plane().eval(), pic, 1024)
    assert len(spots) == 1 and spots[0].score > 0.9 and min(spots[0].box) > 0
