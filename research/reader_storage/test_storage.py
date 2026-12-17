import lzma
import struct

import pytest
import torch
from safetensors.torch import save, load

from research.reader_storage import pack as p, unpack_reader as u


def source():
    x = torch.linspace(-1, 1, 8192).view(64, 128)
    x[0].zero_()
    return save(
        {
            "layers.0.qkv.weight": x,
            "layers.0.qkv.bias": torch.arange(64, dtype=torch.float32),
            "book.codes": torch.arange(64, dtype=torch.uint8),
            "book.centers": (3 * x).clone(),
        },
        metadata={"model": "fixture"},
    )


@pytest.mark.parametrize("mode", p.PROFILES)
def test_roundtrip(mode):
    raw = source()
    b, plan, copy, measure = p.transcode(raw, "reader", mode)
    assert u.tensor_body(b, plan) == copy and measure["raw"] == 64
    if mode == "original":
        assert copy == raw
    old = load(raw)
    for name, x in load(copy).items():
        expected = old[name]
        if mode != "original" and name.endswith("weight"):
            expected = expected.bfloat16().float()
        if mode in ("half", "rows") and name == "book.centers":
            expected = expected.half().float()
        assert torch.equal(x, expected)
    with pytest.raises(ValueError):
        u.tensor_body(b + b"x", plan)
    with pytest.raises(ValueError):
        u.tensor_body(b[:-1], plan)


@pytest.mark.parametrize("mode", p.PROFILES)
def test_pen(mode):
    raw = source()
    b, plan, copy, measure = p.transcode(raw, "pen", mode)
    assert u.tensor_body(b, plan) == copy
    old = load(raw)
    for k, x in load(copy).items():
        if x.ndim < 2 or mode == "original":
            assert torch.equal(x, old[k])
        elif mode == "rows":
            assert ((x - old[k]).abs().amax(1) <= old[k].abs().amax(1) / 2046 + 1e-6).all()
        else:
            assert torch.equal(x, old[k].half().float())


@pytest.mark.parametrize(
    "name", ["..", "../test", "d//e", "/var", "a/", "C:x", "a\\b", "~root", "a/../b"]
)
def test_path(name):
    with pytest.raises(ValueError):
        u.local(name)


def payload():
    inv = p.dump({"members": {u.TABLE: {"sha256": u.digest(b"hi"), "bytes": 2}}})
    block = lzma.compress(inv, preset=1)
    header = p.dump({"entries": [["inventory.json", len(block), u.digest(inv), []]]})
    return u.MAGIC + struct.pack("<I", len(header)) + header + block


def test_auth(tmp_path):
    f = tmp_path / "archive"
    f.write_bytes(payload())
    with pytest.raises(ValueError):
        u.install(f, "1" * 64, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    with pytest.raises(FileExistsError):
        u.install(f, u.digest(f.read_bytes()), tmp_path)
    with pytest.raises(ValueError):
        u.unpack(payload() + b"!", tmp_path / "b")
    t, q = u.unpack(payload(), tmp_path / "c")
    assert q["bytes"] == 2 and t == u.digest((tmp_path / "c/inventory.json").read_bytes())


def test_pinned_assets():
    for m in p.PROFILES:
        for role in ("vision", "fixed"):
            assert p.transcode(source(), role, m)[2] == source()
        assert (
            p.method(m, "projection", "encoder.optical.1.weight", {"dtype": "F32", "shape": [128, 384]})
            == "planes"
        )
