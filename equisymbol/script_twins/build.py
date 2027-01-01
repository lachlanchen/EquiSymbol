"""Compile the existing browser engine with a conditional camera output layer."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from equisymbol.open_reading import build as base
from equisymbol.portable_lines.build import link, GROUPER

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "build.py", HERE / "fork.inc", *base.SOURCES]


def bitmap(split):
    if len(split) != 8192:
        raise ValueError("Missing extension positions")
    return bytes(
        sum(int(split[k + i]) << i for i in range(8)) for k in range(0, 8192, 8)
    )


def source(split):
    data = ",".join(map(str, bitmap(split)))
    block = base.substitute((HERE / "fork.inc").read_text(), "FORK_BITMAP", data)
    code = base.source()
    before = code.index("inline int glyph(F direct")
    after = code.index("void scan(int w) {", before)
    code = code[:before] + block + "\n" + code[after:]
    code = base.substitute(
        code, "s.linear(tmp, aux, n, c, 192);", "s.linear(tmp, aux, n, c, 208);"
    )
    return base.substitute(
        code, "glyph(scores, aux + i * 192);", "glyph(scores, aux + i * 208);"
    )


def compile_wasm(split, *, fixture=False):
    body = source(split)
    if fixture:
        body += """
API(checkGlyph) int checkGlyph() { return glyph(mainX,mainX+97); }
"""
    with TemporaryDirectory(prefix="ink-forks-") as td:
        root = Path(td)
        (root / "runs.inc").write_text(
            "\n".join(
                x
                for x in GROUPER.read_text().splitlines()
                if not x.startswith("#include")
            )
            + "\n"
        )
        (root / "field.cpp").write_text(body)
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
                "-o",
                "field.o",
                "field.cpp",
            ],
            cwd=root,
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
                "field.o",
                "-o",
                "field.wasm",
            ],
            cwd=root,
            check=True,
        )
        return (root / "field.wasm").read_bytes()
