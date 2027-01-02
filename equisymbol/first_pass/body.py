"""Read packed BF16 rows into a private, preallocated reader in physical order.

The caller owns the tensors. Do not expose them during the read. A failure
invalidates the whole destination, including any bytes copied before EOF.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
import struct
import sys

import torch

from equisymbol.phrase_ink import alphabet, model, restore

BLOCK = 8 << 20
MAX_HEADER = 1 << 20
TOKEN_TABLE = "model.embed_tokens.weight"


def distinct(pairs):
    out = {}
    for name, value in pairs:
        if name in out:
            raise ValueError("Duplicate address in tensor header")
        out[name] = value
    return out


def signed_json(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Unrecognized model metadata")
    return json.loads(raw, object_pairs_hook=distinct)


def layout(raw, targets):
    """Plan slices only after validating all addresses against the destination."""
    doc = json.loads(raw.decode("utf8"), object_pairs_hook=distinct)
    if not isinstance(doc, dict):
        raise ValueError("Missing parameter table")
    meta = doc.pop("__metadata__", {})
    if not isinstance(meta, dict) or doc.keys() != targets.keys():
        raise ValueError("Different checkpoint inventory")
    ranges = []
    for name, field in doc.items():
        dest = targets[name]
        if (
            not isinstance(field, dict)
            or field.keys() != {"data_offsets", "dtype", "shape"}
            or field["dtype"] != "BF16"
            or dest.dtype != torch.bfloat16
            or not isinstance(field["shape"], list)
            or not all(
                isinstance(x, int) and not isinstance(x, bool) and x > 0
                for x in field["shape"]
            )
            or list(dest.shape) != field["shape"]
            or not dest.is_contiguous()
        ):
            raise ValueError("Unexpected parameter dimensions")
        offsets = field["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(x, int) or isinstance(x, bool) for x in offsets)
        ):
            raise ValueError("Invalid tensor offsets")
        a, b = offsets
        if a < 0 or b - a != 2 * dest.numel() or b <= a:
            raise ValueError("Incorrect byte count")
        ranges.append((a, b, name))
    ranges.sort()
    cursor = 0
    for start, stop, _ in ranges:
        if start != cursor:
            raise ValueError("Tensor gap or overlap")
        cursor = stop
    return ranges, cursor


def exact(fd, buf, hasher):
    view = memoryview(buf)
    while view:
        got = fd.readinto(view)
        if not got:
            raise ValueError("Incomplete model shard")
        hasher.update(view[:got])
        view = view[got:]


def shard(path, pin, targets, buffer):
    """The same bytes feed both the digest and their unique tensor slice."""
    if sys.byteorder != "little":
        raise ValueError("This reader requires little endian BF16")
    digest = sha256()
    with path.open("rb", buffering=0) as fd:
        before = os.fstat(fd.fileno())
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        lead = bytearray(8)
        exact(fd, lead, digest)
        width = struct.unpack("<Q", lead)[0]
        if width < 2 or width > MAX_HEADER:
            raise ValueError("Unsafe header size")
        raw = bytearray(width)
        exact(fd, raw, digest)
        plans, physical = layout(raw, targets)
        if 8 + width + physical != before.st_size:
            raise ValueError("Unexpected checkpoint length")
        span = buffer.numel()
        if (
            buffer.device.type != "cpu"
            or buffer.ndim != 1
            or not buffer.is_contiguous()
            or buffer.dtype != torch.uint8
            or not span
        ):
            raise ValueError("Need a nonempty contiguous host buffer")
        block = memoryview(buffer.numpy())
        for start, stop, name in plans:
            out = targets[name].view(torch.uint8).view(-1)
            if out.device.type == "cpu":
                # The embedding is needed by both glyph tables; read directly
                # into its temporary destination without a second CPU copy.
                exact(fd, memoryview(out.numpy()), digest)
                continue
            for offset in range(0, stop - start, span):
                n = min(stop - start - offset, span)
                exact(fd, block[:n], digest)
                # Synchronous hand-off. Only then may the next read reuse it.
                out.narrow(0, offset, n).copy_(buffer[:n], non_blocking=False)
        if fd.read(1) or before.st_size != os.fstat(fd.fileno()).st_size:
            raise ValueError("Unexpected bytes after the tensor payload")
    if digest.hexdigest() != pin:
        raise ValueError("Invalid release asset " + path.name)
    return physical


def targets(net, embedding):
    """Split fused projections into the original attention and MLP addresses."""
    packed = {TOKEN_TABLE: embedding, "model.norm.weight": net.output}
    shape = net.shape
    lengths = {
        "qkv.weight": (
            shape.heads * shape.head,
            shape.kv * shape.head,
            shape.kv * shape.head,
        ),
        "expand.weight": (shape.hidden, shape.hidden),
    }
    for i, block in enumerate(net.layers):
        params = {
            k.replace("qkv.main.", "qkv."): v
            for k, v in block.named_parameters()
            if not v.requires_grad
        }
        if params.keys() != restore.GROUPS.keys():
            raise ValueError("Different fused parameter inventory")
        for key, group in restore.GROUPS.items():
            part = params[key]
            slices = part.split(lengths.get(key, (len(part),)), 0)
            for name, slot in zip(group, slices, strict=True):
                address = f"model.layers.{i}.{name}.weight"
                if address in packed:
                    raise ValueError("Projection used twice")
                packed[address] = slot
    return packed


def metadata(root, shape):
    cfg = signed_json(root / "config.json", alphabet.CONFIG)
    index = signed_json(root / "model.safetensors.index.json", alphabet.INDEX)
    required = dict(
        model_type="qwen3",
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=shape.theta,
        attention_bias=False,
        hidden_size=shape.width,
        num_hidden_layers=shape.layers,
        head_dim=shape.head,
        num_attention_heads=shape.heads,
        num_key_value_heads=shape.kv,
        intermediate_size=shape.hidden,
    )
    if (
        not all(cfg.get(k) == v for k, v in required.items())
        or set(index["weight_map"].values()) != restore.WEIGHTS.keys()
    ):
        raise ValueError("Incompatible upstream model")
    return index


@torch.no_grad()
def load(abc, seed=30270306, device="cuda", root=alphabet.DIRECTORY):
    """Construct a full reader and return its temporary, verified embedding."""
    torch.manual_seed(seed)
    shape = model.dimensions(abc)
    index = metadata(root, shape)
    with torch.device("meta"):
        net = model.Reader(shape)
    for p in net.parameters():
        if not p.requires_grad:
            p.data = p.data.to(dtype=torch.bfloat16)
    net.to_empty(device=device)
    net.geometry()
    net.reset_delta()
    embedding = torch.empty((151936, 2560), device="cpu", dtype=torch.bfloat16)
    packed = targets(net, embedding)
    table = index["weight_map"]
    if table.keys() != packed.keys():
        raise ValueError("Missing or repeated release parameters")
    physical = 0
    buffer = torch.empty(
        BLOCK,
        dtype=torch.uint8,
        device="cpu",
        pin_memory=torch.device(device).type == "cuda",
    )
    for name, digest in restore.WEIGHTS.items():
        bank = {k: v for k, v in packed.items() if table[k] == name}
        physical += shard(root / name, digest, bank, buffer)
    if (
        physical != 8044936192
        or net.count()["base"] * 2 != physical
        or index["metadata"]["total_size"] - physical != 655360
    ):
        raise ValueError("Unassigned checkpoint weights")
    restore.assign(net, abc, device, embedding)
    return net.eval(), embedding
