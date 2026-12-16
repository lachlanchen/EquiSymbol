"""Compile the desktop relation camera and a certified search over visual entries."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
import torch

from equisymbol.relations import encoder, DEFAULT
from . import build_web_pen as web
from .ilm.miniature import WIDTHS

PROTOCOL = "e23efb67f8f67a28632b40bfd7b76a75c009d20d17471ad71d524f532847fe1f"
ROWS = 28533
WIDTH = 64
KERNEL = web.HOME / "recheck.cpp"
SCRIPT = web.HOME / "recheck.js"
INDEX = Path("models/glyph-stream/lines/press-f32.safetensors")
INITIAL = "8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854"
MEMORY = 10 * 1024 * 1024
PARAMETERS = 124480
EXPORTS = "data observe make_code validate seek next_key include_key"


def array(net):
    params = sum(t.numel() for t in net.parameters())
    if net.training or params != PARAMETERS or len(net.layers) != 18:
        raise ValueError("Require the registered relation encoder in evaluation mode")
    offsets = []
    parts = []
    place = 0

    def add(t):
        nonlocal place
        v = t.detach().cpu().numpy()
        if v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Expected finite parameters")
        pos = place
        parts.append(v.tobytes())
        place += v.size
        return "params+" + str(pos)

    with torch.inference_mode():
        for j, width in enumerate(WIDTHS):
            k, bn, nonlin = net.layers[3 * j : 3 * j + 3]
            if k.out_channels != width or k.bias is not None or not isinstance(nonlin, torch.nn.ReLU):
                raise ValueError("Changed optical operator")
            mult = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
            addend = bn.bias - bn.running_mean * mult
            offsets.append(
                "{" + ",".join((add(k.weight.permute(2, 3, 1, 0)), add(mult), add(addend))) + "}"
            )
        head = add(net.readout.weight.T)
    if place != params:
        raise ValueError("Unexpected quantity of parameters")
    desc = (
        f"alignas(64) float params[{place}];\n"
        "constexpr Filter filters[]={" + ",\n".join(offsets) + "};\n"
        "constexpr F project=" + head + ";\n"
    )
    return b"".join(parts), desc


def kernel(header, *, verify=False):
    flags = (
        "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib "
        "-fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math "
        "-std=c++17 -Wall -Werror"
    ).split()
    exports = EXPORTS.split()
    mem = MEMORY
    if verify:
        flags.append("-DVERIFY")
        exports += ["dense", "exhaustive"]
        mem += 8 << 20
    with TemporaryDirectory() as path:
        tmp = Path(path)
        (tmp / "recheck_weights.inc").write_text(header)
        subprocess.run(
            ["clang++", *flags, "-I", tmp, "-c", KERNEL, "-o", "model.o"], cwd=tmp, check=True
        )
        subprocess.run(
            [
                *web.linker(),
                "model.o",
                "--no-entry",
                "--strip-all",
                "--export-memory",
                *["--export=" + x for x in exports],
                f"--initial-memory={mem}",
                f"--max-memory={mem}",
                "-o",
                "model.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "model.wasm").read_bytes()


def runtime(*, verify=False):
    weights, header = array(encoder())
    if web.signature(DEFAULT[0].read_bytes()) != DEFAULT[1] or len(weights) != PARAMETERS * 4:
        raise ValueError("Unexpected relation encoder")
    return dict(wasm=kernel(header, verify=verify), weights=weights)
