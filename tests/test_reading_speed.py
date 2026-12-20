import pytest
import torch

from equisymbol.camera_device import DeviceEye, precision
from research.reading_speed.compare import eligibility


def test_restore():
    options = (
        torch.backends.cudnn.conv,
        torch.backends.cudnn.rnn,
        torch.backends.cuda.matmul,
    )

    def state():
        return tuple(x.fp32_precision for x in options)

    prior = state()
    with pytest.raises(ValueError):
        with precision():
            assert set(state()) == {"ieee"}
            with precision():
                assert set(state()) == {"ieee"}
            raise ValueError("aborted")
    assert state() == prior
    with pytest.raises(ValueError):
        DeviceEye("cpu")


def test_require_both_lanes():
    measured = dict(n=256, same={"cuts": 254, "proposed": 256})
    total = dict(same={"choice_input": 768}, ratio=2.0)
    summary = dict(pictures=measured, all=total)
    timing = {
        name: dict(calls=72, reproduced=72, median_s=t)
        for name, t in (("cpu", 2), ("cuda", 1))
    }
    assert eligibility(summary, timing)["can_reuse_choice"]
    total["same"]["choice_input"] = 767
    assert not eligibility(summary, timing)["can_reuse_choice"]
    assert eligibility(summary, timing)["photo"]
    measured["same"]["cuts"] = 253
    assert not eligibility(summary, timing)["photo"]
    measured["same"]["cuts"] = 256
    timing["cuda"]["reproduced"] = 71
    assert not eligibility(summary, timing)["photo"]
