"""Export a single reproducible offline EquiSymbol installation from a verified manifest.

All released weights stay local. The default build links existing verified tensors and
alphabets on one disk. Use --copy to create an independent deployment on another disk.
Neither mode packages a training set, cached predictions or a browser profile.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from importlib.util import resolve_name
import json
import os
from pathlib import Path
import shutil
import tempfile
from . import start

ROOT = Path(__file__).resolve().parents[2]
GLYPHS = Path("models/glyph-stream")
EYE = GLYPHS / "reading/cuts/eye.safetensors"
DEMO = Path("evidence/stream-v1/one-model/examples")
ALPHABET = tuple(
    GLYPHS / p
    for p in (
        "bytes.json",
        "tiles/manifest.json",
        "tiles/palette.bin",
        "tiles/fonts-hanazono.LICENSE.txt",
        "tiles/fonts-noto-cjk.LICENSE.txt",
        "pen/paint.u8",
        "pen/unambiguous.i32",
    )
)
SOURCES = ("alphabet_lines", "flow_planes", "flow_runs", "phrase_runs", "visual_runs")
UI = tuple(Path("equisymbol/lightbox_ui") / p for p in ("index.html", "app.js", "style.css"))
LOCAL = {"equisymbol", "radial"}


def source_files():
    """Walk package imports including local imports in the camera and the writer."""
    todo = set()
    found = {}

    def visit(key):
        parts = key.split(".")
        if parts[0] == "research":
            raise ValueError(f"Unexpected training import {key}")
        if parts[0] not in LOCAL:
            return
        for i in range(1, len(parts) + 1):
            here = ".".join(parts[:i])
            if here not in found:
                todo.add(here)

    def scan(node, package):
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Import):
                for k in stmt.names:
                    visit(k.name)
            elif isinstance(stmt, ast.ImportFrom):
                name = resolve_name("." * stmt.level + (stmt.module or ""), package)
                visit(name)
                for k in stmt.names:
                    visit(name + "." + k.name)

    scan(ast.parse(Path(start.__file__).read_text()), "")
    while todo:
        namespace = todo.pop()
        name = Path(*namespace.split("."))
        path = name / "__init__.py"
        here = namespace
        if not (ROOT / path).is_file():
            path = name.with_suffix(".py")
            here = namespace.rpartition(".")[0]
        if not (ROOT / path).is_file():
            found[namespace] = None
            continue
        found[namespace] = path
        code = (ROOT / path).read_bytes()
        if str(ROOT).encode("utf8") in code:
            raise ValueError(f"Absolute project path in {path}")
        scan(ast.parse(code, filename=str(path)), here)
    return sorted(p for p in found.values() if p)


def inventory(model, pin):
    model = Path(model).resolve(strict=True)
    relative = model.relative_to(ROOT)
    if not pin or pin != start.digest(model) or model.name != "model.json":
        raise ValueError("Provide the external SHA-256 of a model manifest")
    spec = json.loads(model.read_bytes())
    base = {"phrases", "reader", "pen", "vision", "projection", "table"}
    if spec["format"] == "one-field/1":
        options = {"body", "pen", "lines", "detect", "words", "directions", "corrections", "layout"}
        if "table" in spec["files"]:
            options.add("table")
    elif spec["format"] == "equisymbol.page.v1":
        options = base | {"detect", "words", "directions", "changes", "layout"}
    elif spec["format"] == "equisymbol.phrase.v1":
        options = base
    else:
        raise ValueError("Unsupported reader")
    if set(spec["files"]) != options:
        raise ValueError("Unexpected model components")
    alphabet = spec.get("alphabet", {})
    if spec["format"] != "one-field/1" and set(alphabet) != set(map(str, ALPHABET)):
        raise ValueError("Unexpected spelling tables")
    yield relative, "manifest", pin, None
    yield EYE, "model", spec["eye"], None
    yield Path("evidence/stream-v1/page-encoder/writing/whole-ink/atlas.json"), "alphabet", None, None
    for item in ALPHABET:
        data = alphabet.get(str(item), {})
        yield item, "alphabet", data.get("sha256"), data.get("bytes")
    for entry in spec["files"].values():
        path = Path(entry["path"])
        if path.is_absolute() or path.suffix not in (".json", ".safetensors", ".bin"):
            raise ValueError("Expected a relative tensor or phrase file")
        source = Path(os.path.normpath(model.parent / path))
        loc = source.relative_to(ROOT)
        if source.resolve(strict=True) != source:
            raise ValueError("Only regular files inside the training installation are accepted")
        yield loc, "model", entry["sha256"], entry["bytes"]


def stage(destination, model, pin, *, copy=False):
    members = {}
    tally = Counter()

    def put(name, category, key=None, n=None, target=None):
        src = ROOT / name
        rel = Path(target or name)
        if src.is_symlink() or src.resolve(strict=True) != src or not src.is_file():
            raise ValueError(f"Expected an ordinary file {name}")
        if rel.is_absolute() or ".." in rel.parts or str(rel) in members:
            raise ValueError(f"Ambiguous member {rel}")
        h = start.digest(src)
        length = src.stat().st_size
        if (key is not None and key != h) or (n is not None and n != length):
            raise ValueError(f"Incorrect model or input digest {name}")
        path = destination / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not copy and category in ("model", "alphabet"):
            os.link(src, path)
        else:
            shutil.copyfile(src, path)
        members[rel.as_posix()] = dict(group=category, bytes=length, sha256=h)
        tally[category] += length

    for p in source_files():
        put(p, "python")
    for stem in SOURCES:
        put(Path("equisymbol") / (stem + ".cpp"), "cxx")
    for k in UI:
        put(k, "browser")
    for demo in ("print.png", "mark.png"):
        put(DEMO / demo, "example", target=Path("examples") / demo)
    put(Path(start.__file__).resolve().relative_to(ROOT), "python", target="__main__.py")
    for address in inventory(model, pin):
        put(*address)
    name = Path(model).resolve().relative_to(ROOT)
    spec = json.loads((destination / name).read_bytes())
    meta = dict(
        edition=1,
        format=spec["format"],
        arm=spec["arm"],
        model=str(name),
        parameters=spec["parameters"],
        weights_sha256=pin,
        bytes=dict(tally),
        members=members,
    )
    (destination / start.INDEX).write_text(
        json.dumps(meta, sort_keys=True, ensure_ascii=True, indent=1) + "\n"
    )
    check, proof = start.verify(destination)
    if check != meta:
        raise ValueError("Manifest mismatch")
    return {k: v for k, v in meta.items() if k != "members"} | dict(
        sha256=proof,
        files=len(members),
        total_bytes=sum(tally.values()) + (destination / start.INDEX).stat().st_size,
    )


def export(destination, model, pin, *, copy=False):
    root = Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"Keep the existing folder {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix="export-") as temp:
        folder = Path(temp) / "kit"
        folder.mkdir(mode=0o700)
        info = stage(folder, model, pin, copy=copy)
        folder.rename(root)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--copy", action="store_true", help="Write an independent copy for another device")
    args = p.parse_args(argv)
    print(json.dumps(export(args.out, args.manifest, args.sha256, copy=args.copy), indent=1))


if __name__ == "__main__":
    main()
