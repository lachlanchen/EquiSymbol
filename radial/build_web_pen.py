"""A binary32 WebAssembly export of the small writer, frozen eye and physical press.

The compiler can be tested on unconstrained weights. The release path only
accepts a terminal student via its authenticated training receipt.
"""

from __future__ import annotations

import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .build_pocket import HOME, linker
from .ilm import small_pen
from .ilm.pen import FILES, INVERSE
from .ilm.tokens import TILES, NATIVE
from .stream_raster import _HEX, pack, special
from .stream_selection_base import ROOT, asset

WASM_BYTES = 48 * 1024 * 1024
DIALECT = "equisymbol-browser-writer/1"
BANK = small_pen.model.BANK
PROTOCOL = "b82bee99b0e341f5ea9ed0864a06fcf621f3f2882775f48653f206f01b9f3318"


def signature(data):
    return sha256(data).hexdigest()


def product(eye, net):
    """Pack binary32 values and emit a C++ layout derived from the source layers."""
    if net.cfg != small_pen.SETTINGS:
        raise ValueError("Expected the compact writer")
    if net.training or eye.training:
        raise ValueError("Use evaluation mode")
    if (
        sum(p.numel() for p in eye.parameters()) != 908352
        or net.sizes()["total"] != small_pen.PARAMETERS
    ):
        raise ValueError("Unexpected inventory")
    items = []
    fields = []
    offset = 0
    used = set()

    def add(x):
        nonlocal offset
        a = x.detach().cpu().numpy()
        if a.dtype != np.float32 or not np.isfinite(a).all() or not a.size:
            raise ValueError("Expected finite binary32 weights")
        items.append(a.astype("<f4", copy=False).tobytes(order="C"))
        ptr = f"params+{offset}"
        offset += a.size
        return ptr

    def convolution(layer, bn):
        if not isinstance(bn, (nn.BatchNorm1d, nn.BatchNorm2d)) or layer.bias is not None:
            raise ValueError("Incorrect camera layout")
        used.update(map(id, (layer.weight, bn.bias, bn.weight)))
        w = layer.weight
        if w.ndim == 4:
            w = w.permute(2, 3, 1, 0)
        scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        return "{" + ",".join(add(x) for x in (w, scale, bn.bias - bn.running_mean * scale)) + "}"

    blocks = []
    for b in eye.blocks:
        blocks.extend(convolution(*pair) for pair in (*b.trunk[::2], b.side))
    if len(blocks) != 16:
        raise ValueError("Expected four camera stages")
    fields.append("constexpr Convolution camera[]={" + ",".join(blocks) + "};")
    fields.append("constexpr Convolution projection=" + convolution(*eye.projection[1:]) + ";")
    if used != set(map(id, eye.parameters())):
        raise ValueError("Unused camera parameter")

    state = dict(net.named_parameters())

    def variable(name, x):
        fields.append(f"constexpr F {name}={add(x)};")

    def layout(name, prefix, count, keys):
        packed = []
        for i in range(count):
            take = keys.split()
            if name == "decoder" and i % 2 == 0:
                take.extend(["listen", "query", "combine"])
            p = [add(state.pop(f"{prefix}.{i}.{k}.weight")) for k in take]
            packed.append("{" + ",".join(p) + "}")
        fields.append("constexpr Block " + name + "[]={" + ",".join(packed) + "};")

    layout("encoder", "page.layers", 6, "first qkv mix second gate contract")
    layout("decoder", "layers", 5, "norm qkv mix norm2 gate finish")
    for k, x in state.items():
        variable(k.replace(".", "_"), x)
    # Only 256 groups or decisions are reachable from this implementation.
    if not torch.equal(net.angle[:, :, :256], net.page.angle[:, :, :256]):
        raise ValueError("Rotation mismatch")
    variable("rotations", net.angle[:, :, :256].reshape(2, 256, 16).transpose(0, 1))
    variable("root_bias", net.paint.bias)
    header = f"alignas(64) float params[{offset}];\n" + "\n".join(fields) + "\n"
    return header, b"".join(items)


def compile_kernel(header):
    flags = (
        "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib "
        "-fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math "
        "-std=c++17 -Wall -Werror"
    ).split()
    with TemporaryDirectory() as path:
        tmp = Path(path)
        (tmp / "visual-weights.inc").write_text(header)
        subprocess.run(
            ["clang++", *flags, "-I", tmp, "-c", HOME / "pen.cpp", "-o", "model.o"], cwd=tmp, check=True
        )
        exports = ["--export=" + k for k in ("view", "eye", "page", "step", "info")]
        subprocess.run(
            [
                *linker(),
                "model.o",
                "--no-entry",
                "--strip-all",
                "--allow-undefined",
                "--export-memory",
                *exports,
                f"--initial-memory={WASM_BYTES}",
                f"--max-memory={WASM_BYTES}",
                "-o",
                "model.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "model.wasm").read_bytes()


def payload(eye, net):
    header, weights = product(eye, net)
    files = inventory()
    if files["bank"] != net.paint.bank.cpu().numpy().tobytes():
        raise ValueError("Drawing inventory changed")
    return dict(wasm=compile_kernel(header), weights=weights, **files)


def inventory():
    ink = small_pen.model.stream_whole_ink.read_pictures(BANK, file=FILES / "paint.u8")
    reverse = asset(ROOT, FILES / "unambiguous.i32", INVERSE).read_bytes()
    palette = ROOT / "models/glyph-stream/tiles"
    meta = json.loads(asset(palette, "manifest.json", TILES).read_bytes())
    atlas = asset(palette, "palette.bin", meta["sha256"]).read_bytes()
    marks = special()
    atlas += pack(marks[" "]).tobytes() + pack(marks["\n"]).tobytes()
    alphabet = meta["alphabet"] + " \n"
    if len(atlas) != 256 * len(alphabet) or len(set(alphabet)) != len(alphabet):
        raise ValueError("Unexpected press dimensions")
    pieces = json.loads(asset(ROOT, "models/glyph-stream/bytes.json", NATIVE).read_bytes())["bytes"]
    return dict(
        bank=ink.numpy().tobytes(),
        reverse=reverse,
        atlas=atlas,
        hex=np.stack(_HEX).astype("u1").tobytes(),
        alphabet=alphabet.encode("utf8"),
        tokens=json.dumps(pieces, separators=(",", ":")).encode("ascii"),
    )


def pack_blobs(blobs):
    raw = b"".join(blobs.values())
    fields = [dict(key=k, size=len(x), sha256=signature(x)) for k, x in blobs.items()]
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    return dict(
        format=DIALECT,
        bytes=len(raw),
        sha256=signature(raw),
        files=fields,
        payload=base64.b64encode(compressed).decode("ascii"),
    )


STATIC = (
    "pen.html",
    "pen.css",
    "core.js",
    "frame.js",
    "camera.js",
    "pen_input.js",
    "pen_engine.js",
    "pen_worker.js",
    "pen_bridge.js",
    "pen_ui.js",
    "pen.cpp",
)
FONT = ("fonts-hanazono.LICENSE.txt", "fonts-noto-cjk.LICENSE.txt")


def credits():
    return "\n\n".join(
        (ROOT / "models/glyph-stream/tiles" / name).read_text(encoding="utf8") for name in FONT
    )


def html_bytes(pack, card):
    from html import escape

    parts = {k: (HOME / k).read_text(encoding="utf8") for k in STATIC}

    def bundle(data):
        return json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )

    def join(*names):
        code = "\n".join(parts[n + ".js"] for n in names)
        if "</script" in code.lower():
            raise ValueError("Inline script end")
        return code

    body = parts["pen.html"]
    content = dict(
        CSS=parts["pen.css"],
        CARD=bundle(card),
        WORKER=join("pen_input", "pen_engine", "pen_worker"),
        FRAME=join("core", "frame", "camera"),
        BRIDGE=join("pen_bridge"),
        UI=join("pen_ui"),
        NOTICES=escape(credits()),
        DATA=bundle(pack),
    )
    for label, value in content.items():
        token = "/*PEN_" + label + "*/"
        if body.count(token) != 1:
            raise ValueError("Invalid template", token)
        body = body.replace(token, value)
    return body.encode("utf8")


def build(pin):
    record = small_pen.SmallPen("guided", pin)
    writer = record.writer
    spec = pack_blobs(payload(writer.camera, writer.model))
    card = dict(
        display="EquiSymbol · Guided",
        writer=small_pen.PARAMETERS,
        eye=908352,
        sha256=record.card["weights"],
        fit=pin,
    )
    data = html_bytes(spec, card)
    details = {k: v for k, v in spec.items() if k != "payload"}
    public = small_pen.model.PUBLIC / "student" / "browser"
    if signature((ROOT / public / "protocol.md").read_bytes()) != PROTOCOL:
        raise ValueError("Registration mismatch")
    paths = [HOME / n for n in STATIC] + [ROOT / "models/glyph-stream/tiles" / n for n in FONT]
    paths.extend([Path(__file__).resolve(), ROOT / public / "protocol.md"])
    return data, dict(
        model=card,
        binary=details,
        html_bytes=len(data),
        html_sha256=signature(data),
        payload_base64_bytes=len(spec["payload"]),
        wasm_memory_bytes=WASM_BYTES,
        bindings={str(f.relative_to(ROOT)): signature(f.read_bytes()) for f in paths},
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit_sha256")
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    data, report = build(args.fit_sha256)
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "writer.html").write_bytes(data)
    (dest / "browser.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    print(signature((dest / "browser.json").read_bytes()))
