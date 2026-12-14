"""Build a self-contained offline visual reader from the signed compact fit."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file

from . import stream_glance_cpu as native

ROOT = native.ROOT
HOME = ROOT / "radial" / "offline"
CARD = ROOT / native.FOLDER / "find-shift.json"
FIT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"
PINS = {
    "stream_glance_cpu.cpp": "a6d015f6217b0f2fde489c860805009b1aabd1397aef8075379cbd8b79cc9227",
    "stream_thumbnail.cpp": "b780a6859a968533e2ec7ece247bcf628c0d06712273ba734b10ba1cf12152a6",
    "stream_glance_cpu.py": "78de31d4b00a9f527c7652e95fdd902d7bc0d75d93f824aa52325736d65683bf",
}
FILES = (
    "portable.cpp",
    "core.js",
    "frame.js",
    "camera.js",
    "glyphs.js",
    "reader.js",
    "reader.html",
    "reader.css",
)
FORMATS = ("f32", "f16", "i8")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def require(path, signature):
    raw = path.read_bytes()
    if digest(raw) != signature:
        raise ValueError(f"Unexpected digest {path.name}")
    return raw


def text(name):
    return require(HOME.parent / name, PINS[name]).decode()


def replace1(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Missing or ambiguous {old[:36]}")
    return source.replace(old, new)


def portable():
    """Same algorithm as the CPU program. Swap machine primitives only."""
    reader = text("stream_glance_cpu.cpp")
    segment = reader[reader.index("constexpr int MAX") : reader.index("inline Vec read")]
    driver = "namespace {\n" + segment + reader[reader.index("// Each pair of accumulators") :]
    for old, new in {
        "_mm256_fmadd_ps": "product",
        "_mm256_max_ps": "vmax",
        "_ZGVdN8v_erff": "error_function",
        "_ZGVdN8v_expf": "exponential",
        "std::": "ops::",
    }.items():
        driver = driver.replace(old, new)
    driver = replace1(
        driver,
        "for (int shift : {1, q + 2, n + 3})",
        "const int offsets[] = {1, q + 2, n + 3};\n        for (int shift : offsets)",
    )
    driver = replace1(
        driver,
        "ops::unique_ptr<Work> area(new (ops::nothrow) Work);\n    if (!area)\n        return -2;",
        "static Work workspace;\n    Work *area = &workspace;",
    )
    plane = text("stream_thumbnail.cpp")
    # WebAssembly uses ties to even for nearest.
    plane = (
        plane[plane.index("namespace {") : plane.index('extern "C" int prepare')]
        + plane[plane.index('extern "C" int pool') :]
    )
    plane = replace1(plane, " ||\n        std::fegetround()!=FE_TONEAREST", "").replace("std::", "ops::")
    return driver, plane


def linker():
    direct = shutil.which("wasm-ld")
    if direct:
        return [direct]
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    candidates = list(sysroot.glob("lib/rustlib/*/bin/rust-lld"))
    if len(candidates) != 1:
        raise RuntimeError("Install wasm-ld or rust-lld")
    return [str(candidates[0]), "-flavor", "wasm"]


def compile_engine():
    with TemporaryDirectory() as path:
        tmp = Path(path)
        reader, plane = portable()
        (tmp / "reader.inc").write_text(reader)
        (tmp / "thumbnail.inc").write_text(plane)
        flags = [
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
            "-fno-trapping-math",
            "-std=c++17",
            "-Wall",
            "-Werror",
        ]
        subprocess.run(
            ["clang++", *flags, "-I", tmp, "-c", HOME / "portable.cpp", "-o", "kernel.o"],
            cwd=tmp,
            check=True,
        )
        exports = ["dimensions", "location", "thumbnail", "infer"]
        size = 8 * 1024 * 1024
        subprocess.run(
            [
                *linker(),
                "kernel.o",
                "--no-entry",
                "--export-memory",
                *(f"--export={key}" for key in exports),
                "-z",
                "stack-size=131072",
                f"--initial-memory={size}",
                f"--max-memory={size}",
                "--strip-all",
                "-o",
                "kernel.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (tmp / "kernel.wasm").read_bytes()


def state():
    text("stream_glance_cpu.py")
    info = json.loads(require(CARD, FIT))
    path = (ROOT / info["file"]).resolve()
    if not (
        path.is_relative_to(ROOT)
        and info["steps"] == info["total"] == 13575
        and info["parameters"] == native.PARAMETERS
        and info["arm"] == "shift"
        and info["stage"] == "find"
    ):
        raise ValueError("Wrong network")
    require(path, info["weights"])
    return load_file(str(path))


def matrices(model):
    # Trace the native packing once with sentinel weights. Preserve even the
    # partial final output group. No training or evaluation inputs are read.
    marked = {key: np.zeros_like(val) for key, val in model.items()}
    dims = []
    for key, block in marked.items():
        if block.ndim != 2 or not key.endswith(".weight") or key == "field.special.weight":
            continue
        block[:] = 1000 + len(dims)
        dims.append((block.shape[1], (block.shape[0] + 15) // 16 * 16))
    layout = native.packed(marked)
    spans = []
    for i, (k, n) in enumerate(dims):
        pos = np.flatnonzero(layout == i + 1000)
        start = int(pos[0])
        if not (
            int(pos[-1]) < start + n * k
            and (layout[start : start + k * n] == 1000 + i).sum() == len(pos)
        ):
            raise ValueError("Unexpected weight layout")
        spans.append((start, k, n))
    return sorted(spans)


def encode(model, fmt):
    data = native.packed(model)
    if fmt in ("f32", "f16"):
        raw = data.astype("<f4" if fmt == "f32" else "<f2")
        if not np.isfinite(raw).all():
            raise ArithmeticError("Nonfinite stored parameter")
        return raw.tobytes(), []
    if fmt != "i8":
        raise ValueError(fmt)
    cursor = 0
    record = bytearray()
    specs = matrices(model)
    for start, k, n in specs:
        if cursor > start:
            raise ValueError("Overlapping ranges")
        record.extend(data[cursor:start].astype("<f4").tobytes())
        weights = data[start : start + k * n].reshape(n // 16, k, 16)
        scale = np.max(np.abs(weights), axis=1, keepdims=True) / np.float32(127)
        scale[scale == 0] = 1
        x = np.rint(weights / scale)
        if np.abs(x).max() > 127:
            raise ArithmeticError("Unexpected signed range")
        record.extend(scale.astype("<f4").tobytes())
        record.extend(x.astype("i1").tobytes())
        cursor = start + k * n
    record.extend(data[cursor:].astype("<f4").tobytes())
    return bytes(record), specs


def assets(kernel, model, fmt):
    data, specs = encode(model, fmt)
    meta = dict(
        fit=FIT,
        format=fmt,
        kernel_sha256=digest(kernel),
        data_sha256=digest(data),
        weights=len(data),
        scales=sum(z[2] for z in specs),
        code=len(kernel),
        parameters=native.PARAMETERS,
        regions=specs,
    )
    encode64 = lambda buf: base64.b64encode(buf).decode("ascii")  # noqa: E731
    return {**meta, "kernel": encode64(kernel), "data": encode64(data)}


VOCAB = ROOT / "models/glyph-stream/bytes.json"
VOCAB_SHA = "98de8154a5583711163b1229caeb972dcd8a5fa31c4a4e8e209cad2c9d7ed4ed"


def vocabulary():
    # A reversible projection for typed text. Never passed into the reader.
    rows = json.loads(require(VOCAB, VOCAB_SHA))["bytes"]
    if len(rows) != 16368:
        raise ValueError("Unexpected BPE table")
    data = bytearray()
    for code in rows:
        unit = base64.b64decode(code, validate=True)
        if not 1 <= len(unit) < 256:
            raise ValueError("Invalid byte piece")
        data.append(len(unit))
        data.extend(unit)
    return bytes(data)


def page(bundle):
    base = (HOME / "reader.html").read_text()
    base = replace1(base, "<!--STYLE-->", "<style>\n" + (HOME / "reader.css").read_text() + "\n</style>")
    program = "\n".join(
        (HOME / f).read_text() for f in ("core.js", "frame.js", "camera.js", "glyphs.js", "reader.js")
    )
    if "</script" in program.lower():
        raise ValueError("Unsafe end tag")
    raw = vocabulary()
    data = {
        **bundle,
        "dictionary": base64.b64encode(raw).decode("ascii"),
        "dictionary_sha256": digest(raw),
    }
    base = replace1(base, "<!--ASSETS-->", json.dumps(data, separators=(",", ":")))
    return replace1(base, "<!--PROGRAM-->", program).encode()


def build(fmt="f32"):
    weights = state()
    pack = assets(compile_engine(), weights, fmt)
    html = page(pack)
    report = {k: v for k, v in pack.items() if k not in ("kernel", "data", "regions")}
    files = [*[(HOME.parent / f) for f in PINS], *[(HOME / f) for f in FILES], VOCAB, Path(__file__)]
    report.update(
        bytes=len(html),
        dictionary_bytes=len(vocabulary()),
        sha256=digest(html),
        source={str(f.relative_to(ROOT)): digest(f.read_bytes()) for f in files},
    )
    return html, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--format", choices=FORMATS, default="f32")
    args = p.parse_args()
    html, report = build(args.format)
    with args.output.open("xb") as dest:
        dest.write(html)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
