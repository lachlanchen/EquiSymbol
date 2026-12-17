"""Synthetic test of the packing, score feedback and common schedule."""

import numpy as np
import torch
from types import SimpleNamespace
import pytest
from . import material as m, learn as run


def test_packs(tmp_path):
    # Source 0,1 has the same 3-mark sequence twice, overlapping itself.
    np.save(tmp_path / "observation.npy", np.repeat(np.arange(9, dtype="f2")[:, None], 384, 1))
    np.array([1, 2, 1, 2, 1, 3, 4, 5, 5], dtype="<i4").tofile(tmp_path / "source.bin")
    np.array([0, 2, 2, 3, 0, 1, 2], dtype="<u2").tofile(tmp_path / "starts.bin")
    np.save(tmp_path / "palette.npy", np.array([1, 5, 8]))
    events = np.array(
        [
            [3, 0, 0, 2],
            [1, -1, 8, 0],
            [1, 2, 1, 1],
            [1, 3, 2, 1],
            [1, 0, 1, 1],
            [0, -1, 0, 0],
            [1, 1, 5, 2],
            [0, -1, 0, 0],
        ],
        dtype="<i4",
    )
    # Three end marks copied here are fixed occurrences for the packing test.
    info = np.array([[0, 0, 0, 6, 6, 0], [6, 6, 5, 3, 2, 2]], dtype="<i8")
    c = SimpleNamespace(root=tmp_path, records=info, events=events)
    d = m.Material(c, "cpu")
    p = m.Pack(np.array([1, 0]), 8, 8, 8, 8, 9)
    f = d(p)
    assert f.obs[..., 0].tolist() == [[4, 5, 5, 0, 0, 0, 0, 0], [1, 2, 1, 2, 1, 3, 0, 0]]
    assert f.starts[1, 0, :2].tolist() == [0, 2] and f.count[1, 0] == 2
    assert f.literal[0, 0] == 1 and f.literal[1, 1] == 2
    assert f.history[1, 0, :, 0].tolist() == [1, 1, 2, 1]
    assert f.live.sum() == 8
    a, _ = run.start(d.device)
    b, _ = run.start(d.device)
    assert run.io.signature(a) == run.io.signature(b)
    joint = run.loss(a, f, p.steps, True)
    orig = run.loss(b, f, p.steps, False)
    assert 0 < joint < orig and torch.isfinite(orig)
    joint.backward()
    assert all(torch.isfinite(z.grad).all() for z in a.parameters())


def test_rate_and_duration():
    assert run.rate(500, 10000) == pytest.approx(0.0007)
    assert run.rate(10000, 10000) == pytest.approx(0.0007 * 0.06)
    assert run.passes([0.03, 0.04])["passes"] == 8
    assert run.passes([0.04, 0.2])["passes"] == 4
    assert run.passes([0.32, 0.2])["passes"] < 4
