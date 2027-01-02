"""Exercise physical order, pinned payloads, duplicate addresses and shapes."""

from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
import json
import struct

import pytest
from safetensors.torch import save
import torch

from equisymbol.first_pass import body


def make():
    return {
        name: torch.arange(n * 2).reshape(n, 2).to(torch.bfloat16)
        for name, n in (("c", 9), ("a", 5), ("b", 7))
    }


def test_exact_different_order(tmp_path):
    source = make()
    raw = save(source, metadata={"kind": "toy"})
    values = {k: torch.zeros_like(v) for k, v in source.items()}
    path = tmp_path / "rows.safetensors"
    path.write_bytes(raw)
    assert (
        body.shard(
            path, sha256(raw).hexdigest(), values, torch.empty(5, dtype=torch.uint8)
        )
        == 84
    )
    assert all(torch.equal(values[k], v) for k, v in source.items())


@pytest.mark.parametrize(
    "how", ["flip", "short", "tail", "header", "extra", "dtype", "missing"]
)
def test_reject(tmp_path, how):
    source = make()
    data = bytearray(save(source))
    pin = sha256(data).hexdigest()
    if how == "flip":
        data[-1] ^= 1
    if how == "short":
        del data[-1]
    if how == "tail":
        data += b"!"
    if how == "header":
        data[:8] = struct.pack("<Q", 2**60)
    if how == "extra":
        source["z"] = source["c"]
    if how == "dtype":
        source["a"] = source["a"].float()
    if how == "missing":
        del source["a"]
    path = tmp_path / "record"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        body.shard(path, pin, source, torch.empty(7, dtype=torch.uint8))


@pytest.mark.parametrize("change", ["repeat", "hole", "overlap", "bool", "negative"])
def test_bounds(change):
    v = {
        "a": dict(dtype="BF16", data_offsets=[0, 2], shape=[1]),
        "b": dict(dtype="BF16", data_offsets=[2, 4], shape=[1]),
    }
    if change == "hole":
        v["b"]["data_offsets"] = [3, 5]
    if change == "overlap":
        v["b"]["data_offsets"] = [0, 2]
    if change == "bool":
        v["b"]["shape"] = [True]
    if change == "negative":
        v["a"]["data_offsets"] = [-2, 0]
    raw = json.dumps(v)
    if change == "repeat":
        raw = '{"a": {}, ' + raw[1:]
    with pytest.raises(ValueError):
        body.layout(raw.encode(), {k: torch.zeros(1, dtype=torch.bfloat16) for k in v})


def test_one_byte_reads():
    class Short(BytesIO):
        def readinto(self, data):
            return super().readinto(data[:1])

    out = bytearray(10)
    h = sha256()
    body.exact(Short(b"0123456789"), out, h)
    assert h.digest() == sha256(out).digest() == sha256(b"0123456789").digest()
    with pytest.raises(ValueError):
        body.exact(Short(b"012"), out, sha256())


def test_release_shapes_without_tensor_data():
    shape = body.model.dimensions(SimpleNamespace(width=15000, count=14980))
    with torch.device("meta"):
        net = body.model.Reader(shape)
        tables = body.targets(net, torch.empty(151936, 2560))
    assert (
        len(tables) == 398 and 2 * sum(t.numel() for t in tables.values()) == 8044936192
    )
    assert tables["model.layers.0.self_attn.q_proj.weight"].shape == (4096, 2560)
    assert tables["model.layers.35.self_attn.k_proj.weight"].shape == (1024, 2560)
    assert tables["model.layers.35.mlp.gate_proj.weight"].shape == (9728, 2560)


def test_factory_is_local():
    from equisymbol.first_pass import studio
    from tools.ready_studio.runtime import Ready
    from equisymbol.field_studio.release import ACTIVE

    other = Ready(None, "")
    ours = Ready(None, "")
    desk = studio.factory(ours, ACTIVE)
    assert desk.ready.factory is studio.session and other.factory is None
    ours.close()
    with pytest.raises(RuntimeError):
        studio.factory(ours, ACTIVE)
