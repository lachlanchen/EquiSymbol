"""Prepare a private snapshot of the native, two-page terminal reader."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .start import validate, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUB = ROOT / "evidence/stream-v1/question-desk"
INDEX = ".local/stream-v1/return-value/cloze.json"
PIN = "6c9b8c73ae7088f931ec5fff1c29795738df4a2359d5085d1970d75e9bf08f37"
FONT = "models/glyph-stream/tiles/"
ALPHABET = (
    "models/glyph-stream/bytes.json",
    *(
        FONT + s
        for s in [
            "palette.bin",
            "manifest.json",
            "fonts-noto-cjk.LICENSE.txt",
            "fonts-hanazono.LICENSE.txt",
        ]
    ),
)
START = "research/question_desk/start.py"
# Imported by the application's print layout, even on a plain English request.
PRINT_LAYOUT = (
    "research/twin_print/__init__.py",
    "research/twin_print/draw.py",
    "research/visual_dialogue/__init__.py",
    "research/visual_dialogue/common.py",
)


def models():
    if digest(ROOT / INDEX) != PIN:
        raise ValueError("Wrong bilingual reader")
    d = json.loads((ROOT / INDEX).read_bytes())
    want = d["files"]
    if set(d["parts"].values()) != set(want) or len(want) != 6:
        raise ValueError("Incomplete model")
    for name, r in want.items():
        if (
            digest(ROOT / name) != r["sha256"]
            or (ROOT / name).stat().st_size != r["bytes"]
        ):
            raise ValueError(name)
    return set(want) | set(ALPHABET) | {INDEX}


def get(name):
    p = ROOT / name
    if (
        not p.is_relative_to(ROOT)
        or p.resolve() != p
        or not p.is_file()
        or p.is_symlink()
    ):
        raise ValueError(f"Missing project material {name}")
    return p


def portfolio(code):
    assets = models()
    records = {}
    for name in sorted(set(code) | assets | {START}):
        if (
            name != START
            and name not in assets
            and name not in PRINT_LAYOUT
            and (
                not name.endswith((".py", ".cpp"))
                or not name.startswith(("radial/", "equisymbol/"))
            )
        ):
            raise ValueError(name)
        p = get(name)
        rel = "__main__.py" if name == START else name
        records[rel] = dict(
            source=name, bytes=p.stat().st_size, sha256=digest(p), asset=name in assets
        )
    return dict(format="EquiSymbol/LinkedReader/1", files=records)


def encode(doc):
    return (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode()


def install(dest, doc):
    """Build on this volume. The model files already present are never copied."""
    dest = dest.absolute()
    if dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
        raise ValueError("Supply a new directory under an existing one")
    with TemporaryDirectory(prefix=".reader-stage-", dir=dest.parent) as scratch:
        tmp = Path(scratch) / "new"
        tmp.mkdir(mode=0o700)
        for name, r in doc["files"].items():
            src = get(r["source"])
            path = tmp / name
            if path.resolve() != path or not path.is_relative_to(tmp) or path == tmp:
                raise ValueError("Relative file required")
            path.parent.mkdir(parents=True, exist_ok=True)
            if r["asset"]:
                os.link(src, path)
            else:
                shutil.copyfile(src, path)
        (tmp / "inventory.json").write_bytes(encode(doc))
        if validate(tmp) != doc:
            raise ValueError("Installation did not validate")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tmp.rename(dest)
    return digest(dest / "inventory.json")


def from_receipt(dest, receipt, expected):
    if digest(receipt) != expected:
        raise ValueError("Check the supplied inventory digest")
    doc = json.loads(receipt.read_bytes())
    spec = portfolio([v["source"] for v in doc["files"].values() if not v["asset"]])
    if doc != spec or receipt.read_bytes() != encode(spec):
        raise ValueError("Source files differ from inventory")
    return install(dest, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(from_receipt(args.destination, PUB / "inventory.json", args.sha256))
