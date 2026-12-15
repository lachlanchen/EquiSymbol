"""Export the 8,004-weight visual matcher as a single browser component."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .stream_stroke_recurrence import Strokes
from .build_form_reader import linker, HOME, b64

LIMIT = 393216


def tensors(net: Strokes):
    if net.training or sum(p.numel() for p in net.parameters()) != 8004:
        raise ValueError("An evaluation eye is required")
    blocks = []
    lines = []
    used = set()
    offset = 0

    def pack(x):
        nonlocal offset
        values = x.detach().cpu().numpy().astype("<f4").ravel()
        if not values.size or values.size % 4 or not np.isfinite(values).all():
            raise ValueError("Invalid weight block")
        pointer = "params+" + str(offset)
        blocks.append(values)
        offset += len(values)
        return pointer

    def conv(name, layer):
        w = layer.weight
        k, c, h, b = w.shape
        assert k % 4 == 0 and layer.bias is None and h == b
        used.add(id(w))
        data = w.reshape(k // 4, 4, c, h, b).permute(0, 3, 4, 2, 1)
        lines.append("constexpr const float *" + name + "=" + pack(data) + ";")

    def norm(b):
        used.update((id(b.weight), id(b.bias)))
        s = b.weight / (b.running_var + b.eps).sqrt()
        t = b.bias - b.running_mean * s
        return "{" + pack(s) + "," + pack(t) + "}"

    conv("l0", net.stem[0])
    conv("l1", net.stem[4])
    conv("local", net.local)
    conv("cross", net.cross)
    conv("view", net.view)
    for name, b in (("b0", net.stem[1]), ("b1", net.stem[5]), ("last", net.calibrate)):
        lines.append("constexpr Norm " + name + "=" + norm(b) + ";")
    for name, layers in (("pre", net.before), ("post", net.after)):
        lines.append("constexpr Norm " + name + "[]={" + ",".join(map(norm, layers)) + "};")
    assert used == set(map(id, net.parameters()))
    head = "alignas(64) float params[%d];" % offset
    return "\n".join([head, *lines]), np.concatenate(blocks).tobytes()


def kernel(header):
    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        (tmp / "strokes.inc").write_text(header)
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
                HOME / "stroke_camera.cpp",
                "-o",
                "stroke.o",
            ],
            cwd=tmp,
            check=True,
        )
        exports = ("weights", "pixels", "describe")
        subprocess.run(
            [
                *linker(),
                "stroke.o",
                "--no-entry",
                "--export-memory",
                *(f"--export={k}" for k in exports),
                "-z",
                "stack-size=65536",
                f"--initial-memory={LIMIT}",
                f"--max-memory={LIMIT}",
                "--strip-all",
                "-o",
                "stroke.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "stroke.wasm").read_bytes()


def export(model: Strokes):
    header, weights = tensors(model)
    return dict(kernel=b64(kernel(header)), weights=b64(weights))
