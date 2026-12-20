import orjson
import torch
import pytest
from research.visual_focus.certificate import diagnose, f


def take(weights, sites, goal):
    logits = torch.tensor([weights]).log()
    loc = torch.tensor([sites])
    (w,) = f.decode(logits, loc)
    return diagnose(logits, loc, len(sites), goal, {"point": vars(w)}, w)


def test_tight_barycentric_bound():
    z = take([0.75, 0.25, 0.0], [[4.0, 4.0], [12.0, 4.0]], [4.0, 4.0])
    assert z["sufficient"] and z["achieved"] == pytest.approx(2.0, abs=1e-6)
    assert z["limit"] == pytest.approx(z["achieved"], abs=1e-6)
    weak = take([0.1, 0.85, 0.05], [[4.0, 4.0], [20.0, 4.0]], [4.0, 4.0])
    assert weak["accepted"] and weak["strong_rival"] and not weak["within"]
    overlap = take([0.49, 0.49, 0.02], [[4.0, 4.0], [12.0, 4.0]], [4.0, 4.0])
    for item in (z, weak, overlap):
        assert orjson.loads(orjson.dumps(item)) == item
    assert overlap["within"] and not overlap["sufficient"]
