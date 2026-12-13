"""Shape, optimizer, order and field checks. No corpus or release weights."""

import json
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from radial.stream_shared_brush import (
    Brush,
    SharedBrush,
    SharedGrid,
    SharedReader,
    SCALE,
    FORMAT,
    restore,
)
from research.train_stream_shared_brush import compress, trainer, sha, save, pooled, addresses


def toy(n=256):
    torch.manual_seed(5839)
    return SharedBrush(
        Brush(n), torch.randint(0, 256, (n, 48), dtype=torch.uint8), torch.randn(6, 256, 8)
    )


def test_permutation():
    x = torch.arange(5 * 128).reshape(5, 128)
    v = pooled(x)
    assert v.shape == (2, 40, 8)
    for i in range(5):
        for j in range(16):
            assert torch.equal(v[j % 2, j // 2 * 5 + i], x[i, 8 * j : 8 * j + 8])
    groups = [torch.randint(0, 256, (2, 40)) for _ in range(3)]
    a = addresses(groups, 5)
    assert a.dtype == torch.uint8
    for i in range(5):
        for k in range(48):
            assert a[i, k] == groups[k // 16][k % 2, (k % 16) // 2 * 5 + i]


def test_all_scores_and_gradients():
    v = toy()
    a = v.names.numpy()
    c = v.atoms.detach().numpy().astype("f8")
    allrows = np.stack(
        [sum(c[2 * k + j % 2, a[:, k * 16 + j]] for k in range(3)) for j in range(16)], 1
    ).reshape(len(a), 128)
    assert np.array_equal(v.rows(double=True).detach().numpy(), allrows)
    z = torch.randn(7, 128)
    loss = sum(v.logits(z, i).square().mean() for i in (32, 64, 128))
    loss.backward()
    assert not v.names.requires_grad
    assert (v.atoms.grad.norm(dim=(1, 2)) > 0).all()
    reader = SharedGrid(v.eval().requires_grad_(False))
    decoded, field = reader.scores(z)
    target = SCALE * F.linear(
        F.normalize(z.double(), dim=1), F.normalize(torch.from_numpy(allrows), dim=1)
    )
    torch.testing.assert_close(decoded, target, atol=1e-11, rtol=0)
    force = reader.code(35) * 500
    assert (reader.scores(z, lambda x: x + force)[0].argmax(1) == 35).all()
    with pytest.raises(ValueError):
        reader.linear(torch.zeros((129, 128)))
    with torch.no_grad():
        v.atoms.add_(0.1)
    with pytest.raises(ValueError):
        reader.linear(z)


def test_compress():
    torch.manual_seed(991)
    original = Brush(256).eval()
    a, d = compress(original)
    b, e = compress(original)
    assert d == e and torch.equal(a.names, b.names) and torch.equal(a.rows(), b.rows())
    assert d["trainable"] == 1621806 and d["choices"] == 256 * 48
    assert len(d["sweeps"]) == 12
    assert d["sweeps"][-1]["distortion"] <= d["stages"][-1]["error"] + 1e-6
    assert trainer().files("refit")[0].parent.name == "shared"


def test_profile(tmp_path):
    model = toy()
    path = tmp_path / "encoder.safetensors"
    name = tmp_path / "names.json"
    name.write_text(json.dumps([chr(i + 0x4E00) for i in range(256)]))
    weights = save(path, model)
    doc = dict(
        format=FORMAT,
        width=128,
        threshold=0.35,
        classes=256,
        files={"encoder.safetensors": weights, "names.json": sha(name)},
    )
    card = tmp_path / "reader.json"
    card.write_text(json.dumps(doc))
    reader = SharedReader.load(card, sha(card))
    assert isinstance(reader.grid, SharedGrid) and torch.equal(reader.model.rows(), model.rows())
    state = load_file(path)
    state["names"] = state["names"].float()
    save_file(state, str(tmp_path / "altered.safetensors"))
    with pytest.raises(ValueError):
        restore(tmp_path / "altered.safetensors", 256)
    name.write_text("[]")
    with pytest.raises(ValueError):
        SharedReader.load(card, sha(card))
