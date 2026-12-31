"""Visual choices must depend on ink, with reading quality measured separately."""

import numpy as np
import torch
from PIL import Image
import pytest
from equisymbol import ink_choice as ink


@pytest.mark.parametrize("w,h", [(97, 198), (1, 1), (241, 7), (7, 241)])
def test_background(w, h):
    x = np.random.default_rng(123).integers(256, size=(h, w), dtype=np.uint8)
    a = ink.planes(Image.fromarray(x))
    b = ink.planes(Image.fromarray(255 - x))
    assert a.shape == b.shape == (2, 96, 96)
    assert np.array_equal(a, b)
    assert not ink.bands(np.zeros((h, w), dtype="u1")).any()


def test_four_lines_survive():
    x = np.zeros((140, 150), dtype="u1")
    for j in range(4):
        x[5 + j * 32 : 20 + j * 32, 10:139:3] = 211
    data = ink.planes(Image.fromarray(255 - x))
    assert np.all(data[1].reshape(4, 24, 96).max(axis=(1, 2)) > 0)
    assert np.unique(data[0]).size > 1


def test_one_module_returns_one_logit():
    model = ink.Inspector().eval()
    assert sum(p.numel() for p in model.parameters()) == 13521
    x = Image.new("L", (222, 98), 255)
    assert model.measure(x) == model(torch.zeros(1, 2, 96, 96)).item()
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, 96, 96))


def test_named_weights_must_match(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "photo.safetensors"
    save_file(ink.Inspector().state_dict(), path)
    tag = ink.pages.tag(path.read_bytes())
    assert isinstance(ink.restore("photo", tag, "cpu", tmp_path), ink.Inspector)
    with pytest.raises(ValueError):
        ink.restore("photo", "0" * 64, "cpu", tmp_path)
