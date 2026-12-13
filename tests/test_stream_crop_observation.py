import numpy as np
import pytest
import torch
from radial.stream_reading_pixels import panel
from radial.stream_reading_layer import Layer, FEATURES, HIDDEN
from radial.stream_crop_observation import CropLayer, tone, EXTRA
from research import stream_crop_material as m


def test_exposure_ambiguity():
    # A grey line at double contrast gives the identical normalized pair.
    x = np.full((21, 15), 235, "u1")
    x[2:18, 5:8] = 170
    y = 255 - 2 * (235 - x)
    assert all(np.array_equal(a, b) for a, b in zip(panel(x), panel(y), strict=True))
    assert not np.array_equal(tone(x), tone(y))
    assert tone(x).dtype == np.dtype("float16")
    with pytest.raises(ValueError):
        tone(x.astype("f"))


def test_replay_and_non_letters():
    letters = {c: i for i, c in enumerate("接入的测试A aBbcdDeE。")}
    text = "接入的测试A aBbcdDeE。\n\u0302\ue000" * 5
    x, r, y, d = m.generate(text, "17", letters)
    assert x.shape == (len(y), m.WIDTH)
    assert len(y) > 60 and r.shape == (len(y), EXTRA)
    assert d["counts"]["no_label"] == 10 and d["counts"]["newline"] == 5
    xp, rp, yp, dp = m.generate(text, "17", letters)
    assert d == dp and all(np.array_equal(u, v) for u, v in zip((x, r, y), (xp, rp, yp), strict=True))


def test_nested_layers():
    torch.manual_seed(30)
    base = Layer(11, "field")
    x = torch.randn(2, 20, FEATURES)
    obs = torch.cat((x, torch.randn(2, 20, EXTRA)), dim=-1)
    for fitted in (False, True):
        target = CropLayer(11, fitted)
        diff = sum(v.numel() for v in target.parameters()) - sum(v.numel() for v in base.parameters())
        assert diff == int(fitted) * HIDDEN * EXTRA
        r = target.load_state_dict(base.state_dict(), strict=False)
        assert r.missing_keys == (["tone.weight"] if fitted else [])
        assert not r.unexpected_keys
        assert torch.allclose(base.contextual(x), target.contextual(obs), atol=5e-6)
        if fitted:
            target.contextual(obs)[0, 0, 1].backward()
            assert target.tone.weight.grad.abs().sum() > 0
