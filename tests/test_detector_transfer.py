import torch
import pytest
from research.detector_transfer import folds, observations as o


def test_repeated_pixels():
    pages = [dict(rgb=str(i)) for i in [1, 2, 3, 4, 5, 2, 1, 5]]
    owner = folds.assign(pages)
    assert owner[1] == owner[5] and owner[0] == owner[6]
    for mode in ("inside", "outside"):
        for i, key in enumerate(owner):
            detector = folds.teacher(key, mode)
            training = folds.trainset(pages, owner, detector)
            assert (i in training) == (mode == "inside")
            assert (pages[i]["rgb"] in {pages[j]["rgb"] for j in training}) == (
                mode == "inside"
            )
    with pytest.raises(ValueError):
        folds.teacher(4, "inside")


def test_displacement():
    u = torch.tensor([[0.0, 1, 0, 0, 0, 0], [0.0, 0, 1, 0, 0, 0], [1.0, 0, 0, 0, 0, 0]])
    v = torch.tensor(
        [[0.5, 0.5, 0, 0, 0, 0], [0.0, 0.9, 0.1, 0, 0, 0], [1.0, 0, 0, 0, 0, 0]]
    )
    counts = o.stats(u, v, torch.tensor([1, 1, 3]))
    assert counts["max_error"] < 1e-12
    assert counts["certified"] == counts["certified_wrong"] == 1
    assert counts["stable"] == 1
    assert counts["sums"]["interaction"] < 0


def test_index():
    x = torch.tensor(
        [
            [
                [0.5, 0.5, 0.1, 0.1, 0.1],
                [1.0, 0.99, 0.2, 0.2, 0.0],
                [0.01, 0.99, 0.0, 0.3, 0.1],
            ]
        ]
    )
    keys, valid = o.projection(x)
    assert keys[0, 0] == 48 * 64 + 32 and keys[0, 1] == 96 * 64 - 1
    assert valid.tolist() == [[True, False, False]]
