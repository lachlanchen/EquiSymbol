import json

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from torch import nn

from radial.long_vision import ResidualProjection
from radial.visual_strength import AdaptiveBridgeChat, PictureGate, RequestProjection, layout, perturbed


def test_shared_projection_matches_both_fixed_controls_and_resets():
    torch.manual_seed(37)
    full = ResidualProjection(nn.Linear(24,13),rank=7)
    with torch.no_grad():
        full.up.weight.normal_()
    adaptive = RequestProjection(full)
    x = torch.randn(3,24)
    expected = full.original(x) + nn.functional.linear(full.down(x),full.up.weight*.5)
    assert torch.equal(adaptive(x),full(x))
    with pytest.raises(ValueError):
        with AdaptiveBridgeChat.strength_scope(.5):
            assert torch.equal(adaptive(x),expected)
            raise ValueError("finished")
    assert torch.equal(adaptive(x),full(x))
    assert adaptive.up is full.up and adaptive.down is full.down


def test_layout_and_decision_depend_on_pixels(tmp_path):
    im = Image.new("L",(128,64),"white")
    ImageDraw.Draw(im).rectangle((8,10,100,44),fill="black")
    x = layout(im)
    assert np.isfinite(layout(perturbed(im))).all()
    target = tmp_path/"gate.json"
    target.write_text(json.dumps(dict(coefficients=x.tolist(),intercept=-.5*x.dot(x),constant=None)))
    gate = PictureGate(target)
    assert gate.choose([im]) == gate.choose([im.copy()]) == 1.
    assert gate.choose([Image.new("L",im.size,"white")]) == .5
    assert gate.choose([]) == 1.
