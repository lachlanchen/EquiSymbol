"""Pack the frozen Predict reader without a Python runtime or vocabulary head."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import subprocess
import numpy as np
from safetensors.numpy import load

from .build_pocket import HOME, ROOT, linker

MODELS = ROOT / "models/glyph-stream/address"
PIN = "0c29ff9480d28645dc0018c864e95b811a8664997f1950d2246d0ced994bff57"
FLOATS = 130530
CAPACITY = 16384
MEMORY = 32 * 2**20


def kernel():
    with TemporaryDirectory() as path:
        opts = "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib -fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math -std=c++17 -Wall -Werror".split()
        subprocess.run(
            ["clang++", *opts, "-c", str(HOME / "address.cpp"), "-o", "address.o"], cwd=path, check=True
        )
        subprocess.run(
            [
                *linker(),
                "address.o",
                "--no-entry",
                "--export-memory",
                "--allow-undefined",
                "--export=address",
                "--export=prepare",
                "--export=ask",
                "-z",
                "stack-size=131072",
                f"--initial-memory={MEMORY}",
                f"--max-memory={MEMORY}",
                "--strip-all",
                "-o",
                "kernel.wasm",
            ],
            cwd=path,
            check=True,
        )
        return (Path(path) / "kernel.wasm").read_bytes()


def compact(raw=None, pin=PIN):
    if raw is None:
        raw = (MODELS / "predict.safetensors").read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Incorrect visual model")
    model = load(raw)
    chunks = []

    def add(k, typ="linear"):
        t = model.pop(k + ".weight")
        if t.ndim == 3:
            t = t.transpose(2, 1, 0)
        elif t.ndim == 2:
            t = t.T
        chunks.append(t)
        if typ != "no-bias":
            chunks.append(model.pop(k + ".bias"))

    for j in (0, 1, 3, 4):
        add("visual.transform." + str(j))
    add("visual.identity", "no-bias")
    add("combine")
    for j in range(5):
        for part in ("norm", "mix", "project"):
            add(f"context.{j}.{part}")
    for part in ("readout", "code", "decline"):
        add(part)
    if model or any(v.dtype != np.float32 or not np.isfinite(v).all() for v in chunks):
        raise ValueError("Incompatible weights")
    values = np.concatenate([t.reshape(-1) for t in chunks])
    if len(values) != FLOATS:
        raise ValueError("Unexpected parameter count")
    return values.astype("<f4").tobytes()
