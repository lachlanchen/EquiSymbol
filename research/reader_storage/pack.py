"""Build a self-contained reading desk archive without storing a second optical table."""

from __future__ import annotations
from collections import Counter
from copy import deepcopy
import io
import json
import lzma
import math
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import read, sha, write
from . import unpack_reader as u

RULE = "84fcf8922e2f014f67693760802634e76317df20cfca2a10adcc33bde710e8a3"
START = Path(".local/stream-v1/desk-kit/release")
SOURCE = "a7ca0e0737027ade74593bff21dacd94892ea285eb6ff97531e76246792ad752"
PUBLIC = Path("evidence/stream-v1/reader-storage/")
LOCAL = Path(".local/stream-v1/reader-storage/")
OUT = PUBLIC / "pack.json"
BUNDLE = LOCAL / "book.eqb"
UNPACKER = Path(__file__).with_name("unpack_reader.py")
MAX_SIZE = 42666474
PROFILES = ("original", "linear", "half", "rows")


def dump(x):
    return (
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True) + "\n"
    ).encode("ascii")


def planes(x):
    return np.frombuffer(x.tobytes(), dtype="u1").reshape(-1, x.itemsize).T.tobytes()


def convert(mode, data, shape):
    """The reader's four learned linear maps already use bfloat16 in CUDA autocast."""
    if mode == "raw":
        return data
    x = np.frombuffer(data, "<f4")
    assert len(x) == math.prod(shape) and np.isfinite(x).all()
    if mode == "planes":
        return planes(x)
    if mode == "brain":
        bits = x.view("<u4")
        shortened = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")
        assert np.array_equal(
            shortened, torch.from_numpy(x.copy()).bfloat16().view(torch.int16).numpy().view("<u2")
        )
        assert np.isfinite((shortened.astype("<u4") << 16).view("<f4")).all()
        return planes(shortened)
    if mode == "half":
        y = x.astype("<f2")
        assert np.isfinite(y).all()
        return planes(y)
    if mode != "rows":
        raise ValueError("Unknown efficiency profile")
    x = x.reshape(shape[0], -1)
    scales = np.max(np.abs(x), axis=1).astype("<f4") / np.float32(1023)
    scales[scales == 0] = 1
    q = np.rint(x / scales[:, None]).clip(-1023, 1023).astype("<i2")
    return struct.pack("<II", *q.shape) + scales.tobytes() + planes(q)


def method(profile, role, name, tensor):
    assert profile in PROFILES
    if tensor["dtype"] != "F32":
        return "raw"
    shape = tensor["shape"]
    if profile != "original" and len(shape) >= 2 and math.prod(shape) >= 4096:
        parts = name.split(".")
        if (
            role == "reader"
            and len(parts) == 4
            and parts[0] == "layers"
            and parts[2] in ("qkv", "out", "up", "down")
            and parts[3] == "weight"
        ):
            return "brain"
        if role == "pen":
            return "rows" if profile == "rows" else "half"
        # A title model binds its camera and the downstream optical projection by digest.
        if role == "vision" or (role == "projection" and name.startswith("encoder.optical.")):
            return "planes"
        if profile in ("half", "rows") and role in ("reader", "vision", "projection"):
            return "half"
    return "planes"


def transcode(raw, role, profile):
    offset = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:offset])
    blocks = [raw[:offset]]
    plan = [["raw", offset, offset]]
    resume = 0
    change = Counter()
    for key, v in sorted(
        ((k, t) for k, t in header.items() if k != "__metadata__"), key=lambda v: v[1]["data_offsets"]
    ):
        action = method(profile, role, key, v)
        i, j = v["data_offsets"]
        assert i == resume and i < j
        fragment = raw[offset + i : offset + j]
        stored = convert(action, fragment, v["shape"])
        blocks.append(stored)
        plan.append([action, len(stored), j - i])
        change[action] += math.prod(v["shape"])
        resume = j
    assert resume + offset == len(raw)
    encoded = b"".join(blocks)
    restored = u.tensor_body(encoded, plan)
    if set(change) <= {"planes", "raw"}:
        assert restored == raw
    return encoded, plan, restored, dict(change)


def sources():
    assert sha(START / "inventory.json") == SOURCE
    cfg = read(START / "inventory.json")
    assert (
        cfg["weights_sha256"] == "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"
        and cfg["parameters"] == 20519132
    )
    model = read(START / cfg["model"])
    weights = {
        os.path.normpath(str(Path(cfg["model"]).parent / meta["path"])): name
        for name, meta in model["files"].items()
    }
    assert weights[u.TABLE] == "table"
    return cfg, model, weights


def original(name, desc):
    source = START / u.local(name)
    assert not source.is_symlink()
    raw = source.read_bytes()
    assert u.digest(raw) == desc["sha256"] and len(raw) == desc["bytes"]
    return raw


def freeze(cache, profile):
    start = perf_counter()
    cfg, model, roles = map(deepcopy, sources())
    before = cfg["members"]
    members = {}
    cfg["members"] = members
    cfg["desk"].update(catalogue=False, cpu=None)
    absent = {"catalogue", "decision"}
    sizes = Counter()
    modes = {}
    before_bytes = 0
    entries = []
    stream = io.BytesIO()

    def include(k, group, data):
        nonlocal before_bytes
        assert k not in members
        role = roles.get(k, "fixed")
        plan = []
        if k.endswith(".safetensors"):
            payload, plan, restored, modes[k] = transcode(data, role, profile)
        else:
            payload = restored = data
        token = u.digest(restored)
        if k != "inventory.json":
            members[k] = dict(group=group, bytes=len(restored), sha256=token)
        if k in roles:
            model["files"][role].update(sha256=token, bytes=len(restored))
        before_bytes += len(data)
        if k == u.TABLE:
            return
        key = (token, u.digest(payload))
        if key not in cache:
            cache[key] = lzma.compress(payload, format=lzma.FORMAT_XZ, preset=3)
        compressed = cache[key]
        entries.append([k, len(compressed), token, plan])
        stream.write(compressed)
        sizes[role if k in roles else group] += len(compressed)

    for key, desc in before.items():
        if desc["group"] in absent or key == cfg["model"]:
            continue
        include(key, desc["group"], original(key, desc))
    assert original(cfg["model"], before[cfg["model"]]) and set(roles).issubset(members)
    original_model = original(cfg["model"], before[cfg["model"]])
    include(
        cfg["model"], "manifest", original_model if model == json.loads(original_model) else dump(model)
    )
    cfg["weights_sha256"] = members[cfg["model"]]["sha256"]
    subtotal = Counter()
    for m in members.values():
        subtotal[m["group"]] += m["bytes"]
    cfg["bytes"] = dict(subtotal)
    inv = dump(cfg)
    include("inventory.json", "inventory", inv)
    meta = dump(dict(entries=entries))
    blob = u.MAGIC + struct.pack("<I", len(meta)) + meta + stream.getvalue()
    price = UNPACKER.stat().st_size + len(blob)
    result = dict(
        profile=profile,
        manifest=cfg["weights_sha256"],
        inventory=u.digest(inv),
        digest=u.digest(blob),
        bytes=len(blob),
        installer_bytes=UNPACKER.stat().st_size,
        complete_bytes=price,
        files=len(members) + 1,
        expanded_bytes=before_bytes,
        transforms=modes,
        storage=dict(sizes),
        generated_bytes=members[u.TABLE]["bytes"],
        fits=price <= MAX_SIZE,
        seconds=perf_counter() - start,
    )
    return blob, result


def main(pin):
    start = perf_counter()
    cg = bounds(6, False)
    assert pin == RULE == sha(PUBLIC / "protocol.md") and not OUT.exists() and not BUNDLE.exists()
    LOCAL.mkdir(exist_ok=True, parents=True)
    cache = {}
    assessed = []
    best = None
    for name in PROFILES:
        blob, case = freeze(cache, name)
        with TemporaryDirectory(dir=LOCAL) as scratch:
            inv, table = u.unpack(blob, Path(scratch))
            assert (
                inv == case["inventory"]
                and table["sha256"] == read(START / "inventory.json")["members"][u.TABLE]["sha256"]
            )
        assert name != "original" or case["manifest"] == read(START / "inventory.json")["weights_sha256"]
        assessed.append(case)
        print("profile", name, case["complete_bytes"], case["fits"], flush=True)
        if name == "original":
            continue
        if not best or case["complete_bytes"] < best[0]["complete_bytes"]:
            best = case, blob
        if case["fits"]:
            break
    chosen, body = best
    with BUNDLE.open("xb") as f:
        f.write(body)
    assert sha(BUNDLE) == chosen["digest"]
    assert all(not item["fits"] for item in assessed[1:-1])
    cost = receipt(cg, start)
    assert cost["swap_bytes"] == 0
    write(
        OUT,
        dict(
            bindings=dict(protocol=pin, source=SOURCE, pack=sha(__file__), installer=sha(UNPACKER)),
            profiles=assessed,
            chosen=chosen["profile"],
            complete=chosen["complete_bytes"],
            qwen=4266647442,
            ratio=4266647442 / chosen["complete_bytes"],
            fits=chosen["fits"],
            bundle=chosen["digest"],
            inventory=chosen["inventory"],
            weights=chosen["manifest"],
            cost=cost,
        ),
    )
    print("terminal", chosen["profile"], sha(OUT), flush=True)


def selection(pin):
    assert sha(OUT) == pin
    x = read(OUT)
    assert x["bindings"] == dict(
        protocol=RULE, source=SOURCE, pack=sha(__file__), installer=sha(UNPACKER)
    )
    assert sha(BUNDLE) == x["bundle"] and sha(PUBLIC / "protocol.md") == RULE
    return x


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
