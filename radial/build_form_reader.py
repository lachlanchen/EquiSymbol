"""Export the actual 476,098 learned coordinates to a fixed-memory browser reader."""

from __future__ import annotations
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import base64
import numpy as np

from .build_pocket import linker
from .form_selector import Selector, coordinates

HOME = Path(__file__).resolve().parent / "offline"
LEARNED = 476098
CHARS = 320
LIMIT = 6 * 1024**2


def tensors(model):
    pieces = []
    used = set()
    lines = ["alignas(64) float params[%d];" % LEARNED]
    offset = 0
    weights = model.state_dict()

    def emit(name):
        nonlocal offset
        assert name not in used
        value = weights[name].detach().cpu().contiguous().numpy()
        if value.ndim == 2 and value.shape[0] != 1:
            rows, cols = value.shape
            assert rows % 16 == 0
            value = value.reshape(-1, 16, cols).transpose(0, 2, 1).copy()
        assert value.dtype == np.float32 and np.isfinite(value).all()
        pieces.append(value.astype("<f4", copy=False).tobytes())
        used.add(name)
        k = offset
        offset += value.size
        return "params+" + str(k)

    def layer(name):
        return "{" + emit(name + ".weight") + "," + emit(name + ".bias") + "}"

    def block(group, fields):
        return "{" + ",".join(layer(group + "." + p) for p in fields) + "}"

    lines.append("constexpr const float *positions=" + emit("positions") + ";")
    for key, prefix in (
        ("visual0", "ink.0"),
        ("visual1", "ink.1"),
        ("visual3", "ink.3"),
        ("visual4", "ink.4"),
        ("phead", "head.0"),
        ("shead", "head.1"),
        ("summary", "summary"),
        ("refine", "refine"),
        ("keys", "key"),
        ("look", "look"),
        ("terminal", "stop"),
    ):
        lines.append("constexpr Layer " + key + "=" + layer(prefix) + ";")
    brush = ("norm", "window", "out")
    reader = ("norm", "qkv", "out", "post", "up", "down")
    lines.append(
        "constexpr Brush brushes[]={"
        + ",".join(block("brush." + str(i), brush) for i in range(2))
        + "};"
    )
    lines.append(
        "constexpr Read layers[]={"
        + ",".join(block("global_read." + str(i), reader) for i in range(3))
        + "};"
    )
    lines.append("constexpr Read composer=" + block("composer", reader) + ";")
    if offset != LEARNED or used != weights.keys():
        raise ValueError("Unexpected parameters")
    return "\n".join(lines) + "\n", b"".join(pieces)


def kernel(header):
    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        (tmp / "form_weights.inc").write_text(header)
        subprocess.run(
            [
                "clang++",
                "--target=wasm32",
                "-msimd128",
                "-mbulk-memory",
                "-O3",
                "-ffreestanding",
                "-nostdlib",
                "-fno-exceptions",
                "-fno-rtti",
                "-ffp-contract=off",
                "-fno-math-errno",
                "-std=c++17",
                "-Wall",
                "-Werror",
                "-I",
                tmp,
                "-c",
                HOME / "form_reader.cpp",
                "-o",
                "forms.o",
            ],
            cwd=tmp,
            check=True,
        )
        exports = (
            "weights",
            "position_table",
            "cells",
            "headers",
            "scores",
            "output",
            "locate",
            "compose",
        )
        subprocess.run(
            [
                *linker(),
                "forms.o",
                "--no-entry",
                "--export-memory",
                *(f"--export={k}" for k in exports),
                "-z",
                "stack-size=65536",
                f"--initial-memory={LIMIT}",
                f"--max-memory={LIMIT}",
                "--strip-all",
                "-o",
                "forms.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "forms.wasm").read_bytes()


def b64(buf):
    return base64.b64encode(buf).decode("ascii")


def export(model: Selector):
    header, w = tensors(model)
    pos = coordinates().numpy().astype("<f4").tobytes()
    assert len(pos) == CHARS * 96 * 4 and len(w) == LEARNED * 4
    return dict(kernel=b64(kernel(header)), weights=b64(w), position=b64(pos))
