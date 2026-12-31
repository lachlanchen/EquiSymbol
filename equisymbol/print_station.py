"""Install the CPU line reader into a private folder on the same filesystem.

The resulting folder can be used without the checkout in the import path.
Treat model files as read-only. This tool never changes their permissions.
"""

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
import subprocess

ROOT = Path(__file__).resolve().parents[1]
START = (
    "equisymbol.follow_page",
    "equisymbol.direct_reader",
    "equisymbol.direct_release",
    "equisymbol.document_eye.room",
    "equisymbol.document_eye.standalone",
    "ilm_client",
)
PROGRAMS = ("radial", "equisymbol", "research")
EXTRAS = (
    "equisymbol/phrase_runs.cpp",
    "equisymbol/document_eye/room.html",
    "equisymbol/document_eye/room.js",
    "equisymbol/document_eye/room.css",
)
DESCRIPTORS = (
    "desktop-reading/result-english",
    "desktop-reading/seal-english",
    "desktop-reading/english",
    "stream-camera/delivery",
    "stream-camera/check",
    "direct-reader/cited",
)
FONTS = (
    "models/glyph-stream/tiles/fonts-hanazono.LICENSE.txt",
    "models/glyph-stream/tiles/fonts-noto-cjk.LICENSE.txt",
)


def digest(path):
    h = sha256()
    with path.open("rb") as inp:
        for block in iter(lambda: inp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def local(name):
    p = Path(name)
    if p.is_absolute() or not p.name or ".." in p.parts or p.as_posix() != name:
        raise ValueError("Bad relative name")
    return p


def programs(root=ROOT, starts=START):
    """Trace direct and function-local project imports without executing any."""
    tracked = set(
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                *PROGRAMS,
                "ilm_client.py",
                "tools/station.py",
            ],
            cwd=root,
            text=True,
        ).split("\0")
    )
    sources = {}
    for k in tracked:
        if k.endswith(".py"):
            parts = Path(k).with_suffix("").parts
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            sources[name] = k
    todo = list(starts)
    closed = set()
    for name in starts:
        if name not in sources:
            raise ValueError("Unavailable program " + name)
    while todo:
        name = todo.pop()
        if name in closed:
            continue
        closed.add(name)
        if name not in sources:
            continue
        path = sources[name]
        parent = name.rpartition(".")[0]
        if parent:
            todo.append(parent)
        package = name if path.endswith("/__init__.py") else parent
        tree = ast.parse((root / path).read_bytes(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                todo.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                full = resolve_name("." * node.level + (node.module or ""), package)
                todo.append(full)
                todo.extend(full + "." + a.name for a in node.names)
    keep = {sources[n] for n in closed if n in sources}
    if tuple(starts) == START:
        keep.update(EXTRAS)
        keep.add("tools/station.py")
        if keep - tracked:
            raise ValueError("Untracked program in the station")
    return sorted(keep)


def needed():
    """Find user-only dependencies that vanish under the isolated launcher."""
    import sys

    probe = (
        "import importlib.util as i, json;"
        "print(json.dumps([k for k in ('safetensors','orjson') if i.find_spec(k) is None]))"
    )
    names = json.loads(subprocess.check_output([sys.executable, "-IB", "-c", probe]))
    if not isinstance(names, list) or any(
        k not in ("safetensors", "orjson") for k in names
    ):
        raise ValueError("Cannot determine isolated Python dependencies")
    return names


def wheel_members(package):
    """Return files recorded in the installed wheel, including any notices.

    Install only the local build of these extensions, never a site-packages
    directory or its startup hooks. This remains a same-machine installation.
    """
    from base64 import urlsafe_b64encode
    from importlib.metadata import distribution

    if package not in ("safetensors", "orjson"):
        raise ValueError("No extension rule for this dependency")
    dist = distribution(package)
    root = Path(dist.locate_file("")).resolve()
    files = {}
    for part in dist.files or ():
        name = str(part)
        first = part.parts[0]
        if first == package:
            if part.suffix not in (".py", ".so", ".pyd") or "__pycache__" in part.parts:
                continue
        elif first == package + "-" + dist.version + ".dist-info":
            if part.name not in (
                "METADATA",
                "WHEEL",
            ) and not part.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
                continue
        else:
            continue
        path = root / local(name)
        h = part.hash
        if path.resolve() != path or not path.is_file() or not h or h.mode != "sha256":
            raise ValueError("Missing extension file or checksum")
        key = digest(path)
        if urlsafe_b64encode(bytes.fromhex(key)).decode().rstrip("=") != h.value:
            raise ValueError("Extension differs from its installed record")
        files[name] = (path, key)
    if package + "/__init__.py" not in files or not any(
        k.endswith((".so", ".pyd")) for k in files
    ):
        raise ValueError("Incomplete local extension " + package)
    return files


def collect():
    from . import desktop_capture, direct_reader, paper_search
    from .follow_page import RELEASES
    from .direct_release import MODELS

    index = "evidence/stream-v1/direct-reader/cited.json"
    verified = direct_reader.read(ROOT / index, pin=MODELS["cited"])
    if RELEASES["cited"] != verified["reader"]:
        raise ValueError("Mismatch in the direct reader")
    desktop_capture.validated(RELEASES["printed"])
    catalog = {}

    def record(src, kind, expected=None):
        path = ROOT / local(src)
        dst = src if src != "tools/station.py" else "station.py"
        if not path.is_file() or path.resolve() != path or dst in catalog:
            raise ValueError("Unexpected member " + src)
        key = digest(path)
        if expected and key != expected:
            raise ValueError("Changed member " + src)
        catalog[dst] = dict(src=src, kind=kind, bytes=path.stat().st_size, sha256=key)

    for k, d in verified["files"].items():
        record(k, "asset", d["sha256"])
    record(paper_search.ENGINE.relative_to(ROOT).as_posix(), "asset", paper_search.LINE)
    for key in DESCRIPTORS:
        src = "evidence/stream-v1/" + key + ".json"
        record(src, "record", MODELS["cited"] if src == index else None)
    for k in FONTS:
        if k not in catalog:
            record(k, "notice")
    for k in programs():
        record(k, "program")
    for package in needed():
        for name, (path, key) in wheel_members(package).items():
            slot = "packages/" + name
            if slot in catalog:
                raise ValueError("Duplicate program path")
            catalog[slot] = dict(
                src=name,
                package=package,
                kind="extension",
                bytes=path.stat().st_size,
                sha256=key,
            )
    sizes = Counter()
    for d in catalog.values():
        sizes[d["kind"]] += d["bytes"]
    return dict(
        format="EquiSymbol/Station/1",
        files=catalog,
        release=RELEASES["printed"],
        index=MODELS["cited"],
        size=dict(sizes),
        count=len(catalog),
    )


def place(source, root, inventory):
    libraries = {}
    for rel, d in inventory["files"].items():
        if d["kind"] == "extension":
            name = d["package"]
            if name not in libraries:
                libraries[name] = wheel_members(name)
            if rel != "packages/" + d["src"]:
                raise ValueError("Unexpected extension destination")
            src = libraries[name][d["src"]][0]
        else:
            src = source / local(d["src"])
        dst = root / local(rel)
        if src.resolve() != src or digest(src) != d["sha256"]:
            raise ValueError("Changed installation source")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if d["kind"] == "asset":
            os.link(src, dst, follow_symlinks=False)
        else:
            with dst.open("xb") as fd:
                fd.write(src.read_bytes())
        if dst.stat().st_size != d["bytes"] or digest(dst) != d["sha256"]:
            raise ValueError("Failed to install " + rel)
    index = root / "inventory.json"
    with index.open("xb") as f:
        f.write(
            (
                json.dumps(inventory, sort_keys=True, indent=2, allow_nan=False) + "\n"
            ).encode()
        )
    return digest(index)


def install(target):
    if target.is_symlink() or target.exists():
        raise FileExistsError("Choose a new folder")
    catalog = collect()
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp) / "station"
        root.mkdir(mode=0o700)
        key = place(ROOT, root, catalog)
        if target.exists() or target.is_symlink():
            raise FileExistsError("The destination is already in use")
        root.rename(target)
    return dict(
        folder=str(target), inventory=key, size=catalog["size"], files=catalog["count"]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "target", type=Path, help="New private directory on the model volume"
    )
    args = cli.parse_args()
    os.umask(0o077)
    try:
        print(json.dumps(install(args.target), sort_keys=True))
    except (OSError, ValueError, ImportError) as problem:
        cli.exit(1, f"Station unavailable. {problem}\n")


if __name__ == "__main__":
    main()
