"""Export a portable directory with one model. No training files or older weights."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from hashlib import sha256
from importlib.util import resolve_name
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[2]
GLYPH = Path("models/glyph-stream")
DATA = (
    "tiles/fonts-hanazono.LICENSE.txt",
    "tiles/fonts-noto-cjk.LICENSE.txt",
    "tiles/manifest.json",
    "tiles/palette.bin",
    "bytes.json",
    "pen/paint.u8",
    "pen/unambiguous.i32",
    "reading/cuts/eye.safetensors",
)
KERNELS = (
    "radial/stream_glance_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    "radial/stream_budget_cpu.cpp",
    "radial/stream_field_cpu.cpp",
    "radial/offline/frame.js",
    "radial/offline/camera.js",
    "radial/offline/columns.js",
    "radial/offline/spacing.js",
    "radial/offline/texture.js",
)
ENTRY = b"from equisymbol.single import main\nmain()\n"


def dependency_paths():
    """Follow project imports recursively. No rewriting of trained modules."""
    pending = ["equisymbol.single", "equisymbol.__init__", "radial.__init__", "radial.ilm.__init__"]
    seen = set()
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        path = Path(*module.split(".")).with_suffix(".py")
        if not (BASE / path).is_file():
            continue
        tree = ast.parse((BASE / path).read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                ref = resolve_name("." * node.level + (node.module or ""), module.rsplit(".", 1)[0])
                names = [ref, *(ref + "." + t.name for t in node.names if t.name != "*")]
            elif isinstance(node, ast.Import):
                names = [t.name for t in node.names]
            else:
                continue
            for name in names:
                root = name.partition(".")[0]
                if root == "research":
                    raise ValueError("Inference depends on research code " + module)
                if root not in ("equisymbol", "radial"):
                    continue
                pending.append(name)
                if "." in name:
                    pending.append(name.rsplit(".", 1)[0] + ".__init__")
        yield path


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
        return h.hexdigest()


def required(model, pin):
    manifest = model / "model.json"
    if digest(manifest) != pin:
        raise ValueError("Supply the model digest")
    spec = json.loads(manifest.read_bytes())
    cfg = spec["configuration"]
    if cfg["scanner"] not in {"joint", "local"} or not isinstance(cfg["reuse"], bool):
        raise ValueError("Invalid optical layer")
    yield "code", Path("__main__.py"), ENTRY, None
    for path in sorted(dependency_paths()):
        yield "code", path, BASE / path, None
    for name in KERNELS:
        yield "code", Path(name), BASE / name, None
    yield "requirements", Path("requirements-ink.txt"), BASE / "requirements-ink.txt", None
    # The pen validates the size and digest of paint.u8 against this inventory.
    atlas = Path("evidence/stream-v1/page-encoder/writing/whole-ink/atlas.json")
    yield (
        "assets",
        atlas,
        BASE / atlas,
        "29dd4569ff5dbb6265fdc206dd9bb170924fe25b15a2deb03ed3359dc45e5791",
    )
    yield "requirements", Path("requirements-stream.txt"), BASE / "requirements-stream.txt", None
    for name in DATA:
        path = GLYPH / name
        kind = "eye" if name.endswith(".safetensors") else "assets"
        yield kind, path, BASE / path, None
    if cfg["scanner"] == "local":
        path = GLYPH / "lines/center-predict.safetensors"
        yield "scanner", path, BASE / path, spec["sources"]["camera"]
    names = {"model.json": pin, "state.safetensors": spec["state"]}
    if cfg["reuse"]:
        names["optical.bin"] = spec["sources"]["optical"]
    for name, pin in names.items():
        yield (
            "model" if name != "optical.bin" else "measurements",
            Path("model") / name,
            model / name,
            pin,
        )


def check(folder, signature):
    root = Path(folder)
    manifest = root / "system.json"
    if digest(manifest) != signature:
        raise ValueError("Changed release manifest")
    report = json.loads(manifest.read_bytes())
    files = report["files"]
    if {
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    } != set(files) | {"system.json"}:
        raise ValueError("Unexpected files")
    size = Counter()
    for name, row in files.items():
        p = root / name
        if p.is_symlink() or p.stat().st_size != row["bytes"] or digest(p) != row["sha256"]:
            raise ValueError("Changed package member " + name)
        size[row["kind"]] += row["bytes"]
    if size != report["bytes"] or report["model"] != files["model/model.json"]["sha256"]:
        raise ValueError("Inconsistent inventory")
    return report


def build(output, model, pin, *, link=False):
    dst = Path(output).absolute()
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as temp:
        root = Path(temp) / "ilm"
        files = {}
        size = Counter()
        for kind, path, source, expected in required(Path(model).absolute(), pin):
            if str(path) in files or {"research", ".local", "artifacts", "__pycache__"} & set(
                path.parts
            ):
                raise ValueError("Unexpected package path " + str(path))
            out = root / path
            out.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(source, bytes):
                out.write_bytes(source)
            else:
                if source.is_symlink() or not source.is_file() or source.resolve() != source:
                    raise ValueError("Use a regular source " + str(path))
                if link and kind in ("assets", "scanner", "eye", "model", "measurements"):
                    os.link(source, out)
                else:
                    out.write_bytes(source.read_bytes())
            if kind == "code" and (str(BASE).encode() in out.read_bytes()):
                raise ValueError("Local path in " + str(path))
            raw = digest(out)
            if expected and raw != expected:
                raise ValueError("Changed file " + str(path))
            length = out.stat().st_size
            size[kind] += length
            files[str(path)] = dict(bytes=length, sha256=raw, kind=kind)
        index = dict(format=1, model=pin, files=files, bytes=size)
        manifest = root / "system.json"
        manifest.write_text(json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n")
        signature = digest(manifest)
        assert check(root, signature) == index
        root.rename(dst)
    return signature


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("checksum")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    pin = build(args.output, args.model, args.checksum)
    print("system.json", pin)


if __name__ == "__main__":
    main()
