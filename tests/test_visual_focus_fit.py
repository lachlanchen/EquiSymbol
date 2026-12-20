import numpy as np
import pytest
from research.visual_focus import fit


def test_schedule():
    assert fit.rate(512) == 0.002
    assert fit.rate(fit.STEPS) == 0.00005
    with pytest.raises(ValueError):
        fit.rate(fit.STEPS + 1)
    assert fit.STEPS == 12288


def test_tiled_batch(tmp_path):
    f = tmp_path / "fixture.npz"
    p = np.zeros((2, 31, 45), dtype=np.uint8)
    p[0, 10, 6] = 255
    np.savez(
        f,
        wh=np.array([[89, 62], [90, 61]]),
        raw=p.ravel(),
        centres=np.array([[12.0, 20.0], [-1.0, -1.0]], np.float32),
        offsets=np.array([0, 1395, 2790]),
    )
    data = fit.PhotoBatch(f)
    x, wh, targets = data.draw(np.array([0, 1]), np.random.default_rng(123), "cpu")
    assert x.shape[-1] % 16 == x.shape[-2] % 16 == 0
    assert (wh[0].numpy() - np.array([89, 62])).tolist() == (
        targets[0].numpy() - np.array([12, 20])
    ).tolist()
    assert targets[1].tolist() == [-1.0, -1.0]
    u, v = (targets[0].long() // 2).tolist()
    assert x[0, 0, v, u] > 0 and x.count_nonzero() == 1
