import math
import torch
from research.paired_fields import geometry_score as s


def test_reciprocal_bound_despite_floor():
    x = torch.tensor([[0.1], [1.0], [-0.55], [-0.55]], dtype=torch.float64) * 1e-12
    z = s.analyze(torch.cat([x, x]))
    assert z["smallest_query"] < math.log(2)
    assert z["loss"] >= math.log(2) and z["moving"] == 0
    generator = torch.Generator().manual_seed(1200394)
    for exp in (-14, -12, -10, -7, 0, 2):
        for _ in range(32):
            h = torch.randn(8, 6, generator=generator, dtype=torch.float64) * 10.0**exp
            actual = s.analyze(h)
            assert actual["slack"] >= 0
            same = s.analyze(h[:4].repeat(2, 1))
            assert same["loss"] >= math.log(2) - 1e-12


def test_strong_identity_and_common_blank():
    x = torch.eye(4, dtype=torch.float64)
    z = s.analyze(torch.cat((x, x[[1, 0, 3, 2]])))
    assert z["unique"] == 8 and z["clears"]
    assert z["moving"] >= z["lower"] > 0
    flat = s.analyze(torch.zeros((8, 4)))
    assert flat["unique"] == 0 and flat["ties"] == 8
    rows = s.contrast([1.0, -1.0] * 179)
    assert rows["diff"] == 0 and rows["ci"] == [0, 0]


def test_all_grid_and_text_kept():
    args = {
        "input_ids": torch.tensor([1, 2, 999]),
        "pixel_values": torch.randn(12, 4),
        "image_grid_thw": torch.tensor([1, 2, 6]),
    }
    before = args["pixel_values"].clone()
    control = s.g.empty(args)
    assert args["input_ids"] is control["input_ids"]
    assert args["image_grid_thw"] is control["image_grid_thw"]
    assert torch.equal(control["pixel_values"], torch.ones_like(before))
    assert torch.equal(args["pixel_values"], before)
