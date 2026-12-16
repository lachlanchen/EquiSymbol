"""A second offline edition of the writer with a learned line camera.

The detector is an independent payload. The committed pen and press are
never rebuilt or modified while adding the line model.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from equisymbol.vision import PREDICT
from equisymbol.code import CHECKS, _inverse
from . import build_web_pen as web
from .ilm import line_net

MEMORY = 4 * 1024 * 1024
PROTOCOL = "6b74778ef9a9bff0b87622807008266c7e0cf9c1834e64cc20308ae629012819"


def parameters(net):
    if net.training or net.flat:
        raise ValueError("Restore Predict in evaluation mode")
    offset = 0
    seen = set()
    blocks = []
    chunks = []

    def add(t):
        nonlocal offset
        if t is None:
            return "nullptr"
        a = t.detach().cpu().numpy()
        if a.dtype != np.float32 or not a.size or not np.isfinite(a).all():
            raise ValueError("Require finite float32")
        place = f"params+{offset}"
        chunks.append(a.astype("<f4", copy=False).tobytes(order="C"))
        offset += a.size
        return place

    def register(conv, bn=None):
        w = conv.weight
        seen.add(id(w))
        if w.ndim == 4:
            if conv.groups != 1 or conv.dilation != (1, 1):
                raise ValueError("Unexpected filter")
            w = w.permute(2, 3, 1, 0)
        else:
            w = w.T
        if bn is None:
            scale = None
            shift = conv.bias
            seen.add(id(shift))
        else:
            assert conv.bias is None
            scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
            shift = bn.bias - bn.running_mean * scale
            seen.update((id(bn.bias), id(bn.weight)))
        blocks.append("{" + ",".join(map(add, (w, scale, shift))) + "}")

    for layer in list(net.body)[:5]:
        register(layer[0], layer[1])
    for ctx in list(net.body)[5:]:
        for layer in ctx.f:
            register(layer[0], layer[1])
    register(net.locate[0][0], net.locate[0][1])
    for head in (net.locate[-1], net.select[0], net.select[-1]):
        register(head)
    if (
        len(blocks) != 15
        or seen != set(map(id, net.parameters()))
        or offset != line_net.encoder_parameters(net)["total"]
    ):
        raise ValueError("Detector accounting")
    header = (
        f"alignas(64) float params[{offset}];\nconstexpr Filter conv[]={{" + ",".join(blocks) + "};\n"
    )
    return header, b"".join(chunks)


def kernel(header):
    flags = (
        "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib "
        "-fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math "
        "-std=c++17 -Wall -Werror"
    ).split()
    # Share the writer's vector SiLU, including its range and rounding.
    core = (web.HOME / "pen.cpp").read_text()
    body = core[core.index("inline V silu(") : core.index("inline float gelu(")]
    with TemporaryDirectory() as path:
        tmp = Path(path)
        (tmp / "line-weights.inc").write_text(header)
        (tmp / "line-activation.inc").write_text(
            "using I = int __attribute__((ext_vector_type(4)));\n" + body
        )
        subprocess.run(
            ["clang++", *flags, "-I", tmp, "-c", web.HOME / "line_scan.cpp", "-o", "line.o"],
            cwd=tmp,
            check=True,
        )
        subprocess.run(
            [
                *web.linker(),
                "line.o",
                "--no-entry",
                "--strip-all",
                "--export-memory",
                "--export=tensor",
                "--export=locate",
                f"--initial-memory={MEMORY}",
                f"--max-memory={MEMORY}",
                "-o",
                "line.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "line.wasm").read_bytes()


def line_files(net=None):
    if net is None:
        net = line_net.load(*PREDICT)
    header, weights = parameters(net)
    forms = np.stack(_inverse).astype(np.uint8)
    assert forms.shape == (6, 4, 4)
    pairs = np.asarray(CHECKS, dtype=np.uint8)
    return dict(wasm=kernel(header), weights=weights, checks=pairs.tobytes() + forms.tobytes())
