"""One release format for the command line and an offline tab.

Weights are distinct from the executable. Only a verified local data file is
accepted by the worker. The machine code is compiled into the application.
"""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import struct

import numpy as np

from equisymbol.portable_lines.build import link

HERE = Path(__file__).resolve().parent
FILE = HERE / "write.cpp"
WIDTH = 128
SOURCE = 31996
TARGET = 8288
RAW = 72 << 20
BUDGET = 80 << 20
MAGIC = b"EQPEN001"


def sha(raw):
    return sha256(raw).hexdigest()


def compile_wasm(*, probe=False):
    with TemporaryDirectory() as folder:
        output = Path(folder) / "writer.wasm"
        obj = output.with_suffix(".o")
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "--target=wasm32",
                "-c",
                "-O3",
                "-msimd128",
                "-mbulk-memory",
                "-ffreestanding",
                "-nostdlib",
                "-fno-exceptions",
                "-fno-rtti",
                "-Wall",
                "-Wextra",
                "-Werror",
                *(["-DTEST_DOT=1"] if probe else []),
                str(FILE),
                "-o",
                str(obj),
            ],
            check=True,
        )
        subprocess.run(
            [
                str(link()),
                "--no-entry",
                "--export-memory",
                "--strip-all",
                "--stack-first",
                "-z",
                "stack-size=262144",
                str(obj),
                "-o",
                str(output),
            ],
            check=True,
        )
        return output.read_bytes()


def blocks(a):
    """Return a byte per coefficient and a scale for every 128 neighbours."""
    x = np.asarray(a, dtype="<f4")
    if x.ndim != 2 or x.shape[1] % WIDTH != 0 or not np.isfinite(x).all():
        raise ValueError("Unexpected matrix")
    columns = x.reshape(-1, WIDTH)
    scale = np.max(np.abs(columns), axis=1, keepdims=True) / np.float32(127)
    scale[scale == 0] = 1
    q = np.clip(np.rint(columns / scale), -127, 127).astype(np.int8)
    return q.reshape(x.shape), scale.reshape(x.shape[0], -1)


def fields():
    for prefix, n, cap in [("encoder", SOURCE, 96), ("decoder", TARGET, 128)]:
        yield prefix + ".embed.weight", n, 512
        yield prefix + ".position", cap, 0
        for j in range(6):
            name = prefix + ".layers." + str(j) + "."
            seq = [("qkv", 1536, 512), ("combine", 512, 512), ("after", 512, 0)]
            if prefix == "decoder":
                seq += [
                    ("to_query", 512, 512),
                    ("to_kv", 1024, 512),
                    ("out", 512, 512),
                    ("middle", 512, 0),
                ]
            seq += [("expand", 2048, 512), ("reduce", 512, 2048), ("final", 512, 0)]
            for what, r, k in seq:
                yield name + what + ".weight", r, k
                yield name + what + ".bias", r, 0
    yield "bias", TARGET, 0


def tape(weights):
    seen = set()
    data = bytearray()
    integral = floats = units = 0
    worst = 0.0
    for label, n, k in fields():
        if label in seen:
            raise ValueError("Repeated parameter")
        seen.add(label)
        x = np.asarray(weights[label], dtype="<f4")
        if label.endswith(".position"):
            assert x.shape == (512, 512)
            x = x[:n]
        else:
            assert x.shape == ((n, k) if k else (n,))
            units += x.size
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite writer")
        if k:
            q, scale = blocks(x)
            raw = q.tobytes() + scale.astype("<f4", copy=False).tobytes()
            integral += q.size
            dec = q.reshape(-1, 128) * scale.reshape(-1, 1)
            worst = max(worst, float(np.abs(x.reshape(-1, 128) - dec).max()))
        else:
            raw = x.tobytes()
            floats += x.size
        data.extend(raw)
    assert set(weights) == seen
    assert units == 64_772_192
    assert len(data) == integral + integral // 32 + 4 * floats < RAW
    return bytes(data), dict(
        learned=units,
        signed_bytes=integral,
        block_scales=integral // 128,
        float_values=floats,
        tape=len(data),
        tensor_count=len(seen),
        max_weight_difference=worst,
    )


def package(weights, description):
    from equisymbol.ink_translation.addresses import Surface

    ink = Surface(description["grid"])
    names = "".join(ink.names[2:])
    assert len(names) == TARGET - 2
    records = [
        [bytes(ids).decode("ascii"), score] for ids, score, _ in description["runs"]
    ]
    assert len(records) == SOURCE - 4
    digest = sha256()
    for i in range(2, TARGET):
        cell = ink.mark(i)
        assert (cell.width, cell.height) == (32, 32)
        digest.update(cell.rgba)
    meta = dict(names=names, runs=records, letters=digest.hexdigest())
    labels = json.dumps(
        meta, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    raw, sizes = tape(weights)
    package = struct.pack("<8sII", MAGIC, len(labels), len(raw)) + labels + raw
    assert len(package) < BUDGET
    return (
        package,
        dict(
            sha=sha(package),
            size=len(package),
            tape=sha(raw),
            labels=sha(labels),
            letters=meta["letters"],
        ),
        sizes,
    )


def worker_code(binary, spec):
    from base64 import b64encode

    cfg = json.dumps(
        dict(program=b64encode(binary).decode(), **spec), separators=(",", ":")
    )
    return (
        ("function penSpec(){return " + cfg + "}\n") + (HERE / "write.js").read_text()
    ).encode()
