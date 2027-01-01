"""Link the original SIMD kernels with the product camera and direct ink return.

The previous browser reader has a signed replay. Leave it reproducible.
Share its scan, grouping, attention and normalized interval computation.
"""

from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from equisymbol.portable_lines.build import link, GROUPER

HERE = Path(__file__).parent.resolve()
COMMON = HERE.parent / "portable_lines"
SOURCES = [
    HERE / "build.py",
    HERE / "axis.inc",
    COMMON / "build.py",
    COMMON / "read.cpp",
    GROUPER,
]
PIN = "2022e87f63bcf4f67c5c0cf75eca20a9bc9524896b714156e2a7190d757ce98b"


def substitute(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Expected a unique kernel boundary")
    return text.replace(old, new)


def source():
    base = (COMMON / "read.cpp").read_bytes()
    if sha256(base).hexdigest() != PIN:
        raise ValueError("Changed base SIMD implementation")
    body = base.decode()
    # This is one composition unit. The two product axes consume the same
    # optical hidden state as the coarse branch.
    before = "void scan(int w) {"
    body = substitute(body, before, (HERE / "axis.inc").read_text() + "\n" + before)
    start = body.index(
        "    for (int i = 0; i < n; i++)", body.index("F basis = s.pull();")
    )
    stop = body.index("    points[0] = s.i;", start)
    body = (
        body[:start]
        + """    s.linear(tmp, aux, n, c, 192);
    for (int i = 0; i < n; ++i) {
        float scores[97];
        for (int j = 0; j < 97; ++j)
            scores[j] = dot(mainX + i * 96, basis + j * 96, 96);
        actions[i] = glyph(scores, aux + i * 192);
    }
"""
        + body[stop:]
    )
    # We ship the projection for each registered glyph and a neutral point
    # for a literal crop. No vocabulary id is a direct answer detector.
    body = substitute(
        body,
        "uint8_t strip[32 * 1536], letters[960];",
        "uint8_t strip[32 * 1536];\nuint16_t letters[960];",
    )
    body = substitute(body, "if (letters[i] > 95)", "if (letters[i] >= 8287)")
    body = substitute(
        body,
        "copy(aux + 384 * i, optics + 384 * letters[i], 384);",
        "copy(cells + 96 * i, optics + 96 * letters[i], 96);",
    )
    body = substitute(body, "    s.linear(aux, cells, n, D, 96);\n", "")
    # No post-selection word categories. Give back the single winning cut.
    begin = body.index("    float joint[D * 3];")
    end = body.index("\n}", begin)
    body = body[:begin] + body[end:]
    body = body.replace("q > 256 || ", "")
    return body


def compile_wasm():
    with TemporaryDirectory(prefix="ink-axis-") as td:
        root = Path(td)
        (root / "runs.inc").write_text(
            "\n".join(
                x
                for x in GROUPER.read_text().splitlines()
                if not x.startswith("#include")
            )
            + "\n"
        )
        (root / "field.cpp").write_text(source())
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
