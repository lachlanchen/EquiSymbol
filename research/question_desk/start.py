"""A single installed CPU reader. Run as python -IB FOLDER ask ..."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate(root):
    doc = json.loads((root / "inventory.json").read_bytes())
    if doc.get("format") != "EquiSymbol/LinkedReader/1":
        raise ValueError("Unsupported installation")
    for k, r in doc["files"].items():
        p = root / k
        if (
            p.resolve() != p
            or not p.is_relative_to(root)
            or not p.is_file()
            or p.stat().st_size != r["bytes"]
            or digest(p) != r["sha256"]
        ):
            raise ValueError(f"Missing or changed component {k}")
    names = {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    if names != set(doc["files"]) | {"inventory.json"}:
        raise ValueError("Unexpected contents in reader directory")
    return doc


def prepare(root):
    sys.dont_write_bytecode = True
    os.umask(0o077)
    os.environ["ILM_CALLER_DIRECTORY"] = os.getcwd()
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
    ):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    # Some workstations split dependencies between two site-packages trees.
    # Opt in to one additional library directory, never the caller's PYTHONPATH.
    lib = os.getenv("EQUISYMBOL_SITE_PACKAGES")
    if lib:
        import site

        p = Path(lib)
        if not p.is_absolute() or not p.is_dir() or p.name != "site-packages":
            raise ValueError("Supply a trusted absolute Python site-packages directory")
        sys.path.insert(sys.path.index(site.getsitepackages()[0]), str(p))
    sys.path.insert(0, str(root))


def main(argv):
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise ValueError("Launch with python -IB")
    doc = validate(BASE)
    if argv == ["--check"]:
        print(len(doc["files"]), digest(BASE / "inventory.json"))
        return 0
    if argv[:1] != ["ask"]:
        print("Use python -IB FOLDER ask --help or python -IB FOLDER --check")
        return 2
    for key in ("--out", "--out="):
        for i, item in enumerate(argv):
            if key.endswith("=") and item.startswith(key):
                out = item[len(key) :]
            elif key == "--out" and item == key and i + 1 < len(argv):
                out = argv[i + 1]
            else:
                continue
            if Path(out).resolve().is_relative_to(BASE):
                raise ValueError("Keep readings outside the reader directory")
    prepare(BASE)
    from equisymbol.day.linked_run import run

    return run(argv[1:])


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError) as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
