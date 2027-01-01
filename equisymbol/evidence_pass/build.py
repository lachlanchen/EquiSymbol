"""Compile an optional support-capable edition using the unchanged reader source."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from equisymbol.open_reading import build as base
from equisymbol.portable_lines.build import link, GROUPER

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "build.py", HERE / "evidence.inc", *base.SOURCES]


def source(baseline=None):
    edit = base.substitute
    body = base.source() if baseline is None else baseline
    body = edit(
        body,
        "    void linear(F x,",
        "    template<bool accumulate=false> void linear(F x,",
    )
    for i in range(4):
        token = f"h[{i}] = c##i##{i};"
        branch = f"h[{i}] = (accumulate ? h[{i}] + c##i##{i} : c##i##{i});"
        body = edit(body, token, branch)
    block = "int passage(int q, int n, int a, int b) {"
    body = edit(body, block, (HERE / "evidence.inc").read_text() + "\n" + block)
    anchor = "    for (int i = 0; i < 12; i++) {"
    body = edit(
        body,
        anchor,
        """    Tape back{s.i};
    for (int i = 0; i < 12; i++) {
        if (i == 8) {
            copy(forkState, mainX, m * D);
            back = s;
        }""",
    )
    return edit(
        body,
        "    points[1] = s.i;",
        """    secondPass(back, m);
    points[1] = s.i;""",
    )


def compile_wasm(baseline=None):
    with TemporaryDirectory(prefix="ink-support-") as td:
        root = Path(td)
        (root / "runs.inc").write_text(
            "\n".join(
                x
                for x in GROUPER.read_text().splitlines()
                if not x.startswith("#include")
            )
            + "\n"
        )
        (root / "field.cpp").write_text(source(baseline))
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
