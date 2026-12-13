from __future__ import annotations

import copy
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
import pytest
from safetensors.torch import save_file

from radial.stream_brush import Brush
from radial.stream_packed_brush import PackedReader, PackedGrid, PackedBrush, restore
from research.stream_packed_dictionary import labels, update, reduce, Stability


def small(n=101):
    torch.manual_seed(446)
    addresses = torch.randint(256, (n, 32), dtype=torch.uint8)
    atoms = torch.randn(32, 256, 8)
    return PackedBrush(Brush(n), addresses, atoms)


def test_centroid_selection_with_ties_and_empty_words():
    starts = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [1.0, 1.0]]])
    x = torch.tensor([[[1.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])
    ids = labels(x, starts)
    assert ids.tolist() == [[0, 0, 1]]
    assert update(x, starts, ids).tolist() == [[[1.0, 0.5], [2.0, 2.0], [1.0, 1.0]]]


def test_fit_and_exact_endpoints():
    torch.manual_seed(33)
    base = Brush(270).eval()
    packed, report = reduce(base)
    assert report["stages"][0]["distortion"] > report["stages"][1]["distortion"]
    assert report["addresses"] == 270 * 32 and report["atoms"] == 32 * 256 * 8 * 4
    assert packed.rows().shape == (270, 128)
    assert reduce(base)[1] == report
    a = Stability(base.names, packed.rows(double=True))
    _, _, verified1, verified0, _ = a.check(base.names)
    assert verified1.all() and verified0.all()


def test_stability_certificate_is_sufficient():
    old = torch.eye(4)
    new = old.clone()
    new[0] = new[1]
    a = Stability(old, new)
    old_id, new_id, cert, conservative, _ = a.check(torch.cat((old, torch.zeros((1, 4)))))
    assert old_id[1].item() == 1 and new_id[1].item() == 0 and not cert[1]
    assert not cert[-1] and not conservative.any()
    assert Stability(old, old).check(old)[2].all()


def test_balanced_address_before_and_after_edit():
    packed = small().eval().requires_grad_(False)
    grid = PackedGrid(packed)
    x = torch.randn(5, 128)
    effect = 32 * F.normalize(x.double()) @ F.normalize(packed.rows(double=True)).T
    y, fields = grid.scores(x)
    torch.testing.assert_close(grid.linear(x), effect, rtol=0, atol=1e-12)
    torch.testing.assert_close(y, effect, rtol=0, atol=1e-12)
    result, _ = grid.scores(x, lambda f: f + 99 * grid.code(85))
    assert result.argmax(-1).tolist() == [85] * 5
    assert fields.shape == (5, 256)
    with pytest.raises(ValueError):
        grid.scores(x, lambda f: f[:, :4])
    with pytest.raises(ValueError):
        grid.code(True)
    packed.names[0, 0] += 1
    with pytest.raises(ValueError):
        grid.scores(x)


def test_classifier_and_camera_restore(tmp_path):
    m = small(20).train()
    z = torch.rand(7, 1, 48, 48)
    v = m(z)[0]
    v.sum().backward()
    assert m.atoms.grad.isfinite().all() and m.atoms.grad.count_nonzero() > 0 and m.names.grad is None
    out = tmp_path / "small.safetensors"
    save_file(m.state_dict(), str(out))
    picture = Image.new("L", (32, 32), 255)
    pen = ImageDraw.Draw(picture)
    pen.line((4, 4, 26, 24), width=3, fill=0)
    with torch.inference_mode():
        recovered = restore(out, 20).eval().requires_grad_(False)
        letters = [chr(0x4E00 + i) for i in range(20)]
        sensor = PackedReader(recovered, letters, 0.7)
        assert sensor.read(picture, field=True).field is not None
        assert sensor.read(Image.new("L", (32, 32), 255)).decision == "blank"
        assert sensor.read(picture, edit=lambda f: f + 90 * sensor.grid.code(6)).guesses[0] == letters[6]
    invalid = copy.copy(m.state_dict())
    invalid["names"] = invalid["names"].long()
    save_file(invalid, str(out))
    with pytest.raises(ValueError):
        restore(out, 20)
