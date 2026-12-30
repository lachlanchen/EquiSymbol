"""Build the freestanding WebAssembly kernels without an SDK or a JS runtime."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
GROUPER = HERE.parent / "phrase_runs.cpp"


def link():
    if x := shutil.which("wasm-ld"):
        return Path(x)
    root = Path.home() / ".rustup/toolchains"
    return next(root.glob("stable-*/lib/rustlib/*/bin/gcc-ld/wasm-ld"))


def compile_wasm(*, probe=False):
    with TemporaryDirectory(prefix="paper-kernels-") as td:
        root = Path(td)
        target = root / "reader.wasm"
        (root / "runs.inc").write_text(
            "\n".join(
                x
                for x in GROUPER.read_text().splitlines()
                if not x.startswith("#include")
            )
            + "\n"
        )
        args = [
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
            "-I",
            td,
            *(["-DREAD_GEOMETRY=1"] if probe else []),
            str(HERE / "read.cpp"),
            "-o",
            str(root / "reader.o"),
        ]
        subprocess.run(args, check=True)
        subprocess.run(
            [
                str(link()),
                "--no-entry",
                "--export-memory",
                "--strip-all",
                "--stack-first",
                "-z",
                "stack-size=262144",
                str(root / "reader.o"),
                "-o",
                str(target),
            ],
            check=True,
        )
        return target.read_bytes()


if __name__ == "__main__":
    from hashlib import sha256

    payload = compile_wasm()
    print(len(payload), sha256(payload).hexdigest())
