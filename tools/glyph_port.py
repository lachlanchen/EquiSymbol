#!/usr/bin/env python3
"""Check the files, make a private linked installation or start Glyph Studio."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("models/glyph-stream/studio/manifest.json")
VERSION = "equisymbol/studio/1"
LETTERS = "models--Qwen--Qwen3-4B-Instruct-2507"
HUB = Path.home() / ".cache/huggingface/hub" / LETTERS / "snapshots"
FONTS = Path("/usr/share/fonts")


def identify(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return [path.stat().st_size, h.hexdigest()]


def item(root, name):
    part = Path(name)
    if (
        not name
        or part.as_posix() != name
        or part.is_absolute()
        or name == "."
        or ".." in part.parts
    ):
        raise ValueError("Invalid relative name")
    file = root / part
    if file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
        raise ValueError("Expected a file in this installation: " + name)
    return file


def manifest(root=ROOT):
    raw = item(root, str(MANIFEST)).read_bytes()
    v = json.loads(raw)
    if v["format"] != VERSION or not v["files"] or not v["base"] or not v["fonts"]:
        raise ValueError("Unknown or empty inventory")
    rev = v["revision"]
    if len(rev) != 40 or set(rev) - set("0123456789abcdef"):
        raise ValueError("Invalid language snapshot")
    return v, hashlib.sha256(raw).hexdigest()


def verify(root=ROOT, *, external=True, expected=None):
    v, key = manifest(root)
    if expected is not None and expected != key:
        raise ValueError("Wrong installation version")
    count = 0
    for name, record in v["files"].items():
        path = item(root, name)
        if not path.is_file() or identify(path) != record:
            raise ValueError("Missing or changed application file: " + name)
        count += record[0]
    if external:
        # These can be symbolic links inside the ordinary shared caches.
        for base, desc in ((HUB / v["revision"], v["base"]), (FONTS, v["fonts"])):
            for name, record in desc.items():
                path = base / name
                if not path.is_file() or identify(path) != record:
                    raise ValueError("Missing or changed dependency: " + name)
    return dict(
        sha256=key, files=len(v["files"]), bytes=count, external_checked=external
    )


def install(destination, root=ROOT):
    """Materialize only the bounded, enumerated installation, by hard link."""
    info = verify(root, external=False)
    v, pin = manifest(root)
    if pin != info["sha256"]:
        raise ValueError("Installation files changed")
    dest = destination.absolute()
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new folder")
    if not dest.parent.is_dir() or dest.parent.stat().st_dev != root.stat().st_dev:
        raise ValueError("Choose an existing parent on the source disk")
    prepared = Path(tempfile.mkdtemp(prefix=".studio-", dir=dest.parent))
    try:
        for key in (*v["files"], str(MANIFEST)):
            source = item(root, key)
            target = prepared / key
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.link(source, target, follow_symlinks=False)
        (prepared / ".local/multimodal").mkdir(mode=0o700, parents=True, exist_ok=True)
        if verify(prepared, external=False, expected=pin) != info:
            raise ValueError("Unverified installation")
        if dest.exists() or dest.is_symlink():
            raise ValueError("Destination exists")
        prepared.rename(dest)
    except BaseException:
        shutil.rmtree(prepared, ignore_errors=True)
        raise
    return info


def check_engine():
    node = shutil.which("node")
    if (
        not node
        or int(
            subprocess.check_output([node, "--version"], text=True)
            .strip()
            .lstrip("v")
            .split(".")[0]
        )
        < 22
    ):
        raise ValueError("Put Node.js 22 or later on PATH")
    return node


def start(argv):
    if argv not in (["--help"], ["-h"]):
        check_engine()
        verify(external=False)
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from equisymbol.studio_ink import cli

    # File arguments belong to the caller. Keep the project lock independent of
    # the caller's current directory, including a standalone installation.
    here = Path.cwd()
    flags = ("--file", "--question-file", "--drawing", "--out")
    args = list(argv)
    for i, a in enumerate(argv):
        if i and argv[i - 1] in flags and not a.startswith("--"):
            args[i] = str(here / a)
        for k in flags:
            if a.startswith(k + "="):
                args[i] = k + "=" + str(here / a[len(k) + 1 :])
    os.chdir(ROOT)
    return cli.main(args)


def main(argv):
    try:
        if len(argv) == 2 and argv[0] == "link":
            rec = install(Path(argv[1]))
        elif argv and argv[0] == "check" and len(argv) < 3:
            check_engine()
            rec = verify(expected=argv[1] if len(argv) == 2 else None)
        elif argv and argv[0] == "run":
            return start(argv[1:])
        else:
            print(
                "Usage: python tools/glyph_port.py check [SHA256] | link NEW_DIR | run [OPTIONS]"
            )
            return 0 if argv in (["-h"], ["--help"]) else 2
        print(json.dumps(rec))
        return 0
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        print("Glyph Studio · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
