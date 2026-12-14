"""Assemble the same byte stream interpreter for browser and offline audits."""

from pathlib import Path
import base64
import hashlib
import subprocess
import tempfile

from radial.build_pocket import linker, replace1

HOME = Path(__file__).resolve().parent / "offline"
SOURCE = HOME / "column_filter.cpp"


def hash_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def compile_filter():
    with tempfile.TemporaryDirectory() as tmp:
        # Two 16,384 by 32 float planes, weights, readout and stack.
        mem = 5 * 1024**2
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
                "-c",
                SOURCE,
                "-o",
                "sensor.o",
            ],
            cwd=tmp,
            check=True,
        )
        subprocess.run(
            [
                *linker(),
                "sensor.o",
                "--no-entry",
                "--export-memory",
                *(f"--export={x}" for x in ("weights", "line", "output", "run")),
                "-z",
                "stack-size=65536",
                f"--initial-memory={mem}",
                f"--max-memory={mem}",
                "--strip-all",
                "-o",
                "sensor.wasm",
            ],
            cwd=tmp,
            check=True,
        )
        return (Path(tmp) / "sensor.wasm").read_bytes()


def camera(audit=False):
    js = (HOME / "camera.js").read_text()
    js = replace1(
        js,
        "Object.freeze({ from, segment, resize })",
        "Object.freeze({ from, segment, resize, characters, binary, runs, splitTall })",
    )
    if audit:
        js = replace1(js, 'check(bounds.length <= 959, "Too many marks. Choose a shorter image");', "")
        start = js.index("    if (bounds.length === 1)")
        end = js.index("  return Object.freeze", start)
        js = (
            js[:start]
            + "    return {bounds, vertical:isVertical, lines:bands.length};\n  }\n"
            + js[end:]
        )
    return js


def bundle(code, state):
    if len(state) != 34276 * 4:
        raise ValueError("malformed column stack")

    def js(raw):
        return (
            'Uint8Array.from(atob("' + base64.b64encode(raw).decode("ascii") + '"),ch=>ch.charCodeAt(0))'
        )

    return "PocketColumn.load(" + js(code) + "," + js(state) + ");\n"


if __name__ == "__main__":
    w = compile_filter()
    print(len(w), hash_bytes(w))
