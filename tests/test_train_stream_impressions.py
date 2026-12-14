from unittest.mock import patch

import torch
import numpy as np
import pytest

from research import train_stream_impressions as unit
from radial.stream_impressions import Sharpen


def test_accounting():
    counts = [20500 + i * 100 for i in range(13)]
    first = unit.schedule(counts)
    assert first.shape == (16384, 16, 2)
    assert np.array_equal(first, unit.schedule(counts))
    assert np.bincount(first[..., 0].ravel().astype("i8")).tolist() == [20165] * 12 + [20164]
    assert np.max(first[..., 1].astype("i8") - np.asarray(counts)[first[..., 0]]) < 0
    assert unit.rate(1) == 0.001 / 512 and unit.rate(512) == 0.001 and unit.rate(16384) == 0.0001
    with pytest.raises(ValueError):
        unit.rate(0)


def test_same_disposable_steps(tmp_path):
    torch.set_num_threads(1)
    a = np.random.default_rng(42).integers(0, 256, (16, 8, 256), dtype=np.uint8)
    labels = np.arange(16 * 8, dtype="<u2").reshape((16, 8)) % 23
    labels[:, -1] = unit.SKIP
    a.tofile(tmp_path / "inputs.bin")
    labels.tofile(tmp_path / "labels.bin")
    device = torch.device("cpu")

    def head(mode):
        return Sharpen(mode, 23, 5)

    with patch.object(unit, "SITES", 8), patch.object(unit, "Sharpen", head):
        papers = []
        for mode in unit.ARN:
            unused, report = unit.optimize(tmp_path, mode, device, disposable=True)
            assert (
                unused is None and report["sites"] == 16 * 7 and report["initial"] != report["terminal"]
            )
            papers.append(report)
        assert papers[0]["features"] == papers[1]["features"]
        labels[0, 1] = 55555
        labels.tofile(tmp_path / "labels.bin")
        with pytest.raises(ValueError):
            next(unit.batches(tmp_path, device, 16))


def test_archive_binding():
    assert unit.inputs()["panel"] == unit.SOURCE
    with pytest.raises(ValueError):
        unit.archive(None)


def test_program_safety():
    with pytest.raises(ValueError):
        unit.location("other")
    with pytest.raises(ValueError):
        unit.main("eval", "")
