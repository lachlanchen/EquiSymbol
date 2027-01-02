"""Validate and link a Glyph Studio installation with the illustrated reader."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__:
    from . import glyph_port as base
else:
    import glyph_port as base

ROOT = base.ROOT
MANIFEST = Path("models/glyph-stream/illustrated/extra.json")
VERSION = "equisymbol/illustrated/1"


def inventory(root):
    raw = base.item(root, str(MANIFEST)).read_bytes()
    extra = json.loads(raw)
    previous, key = base.manifest(root)
    files = extra["files"]
    if (
        extra["format"] != VERSION
        or extra["previous"] != key
        or not files
        or set(files).intersection(previous["files"])
        or str(MANIFEST) in files
        or str(base.MANIFEST) in files
    ):
        raise ValueError("Incompatible extension or repeated path")
    for name in files:
        base.item(root, name)
    return extra, sha256(raw).hexdigest()


def verify(root=ROOT, *, external=True, expected=None):
    extra, key = inventory(root)
    if expected is not None and key != expected:
        raise ValueError("Wrong extended installation version")
    original = base.verify(root, external=external, expected=extra["previous"])
    size = (
        original["bytes"]
        + (root / base.MANIFEST).stat().st_size
        + (root / MANIFEST).stat().st_size
    )
    for name, record in extra["files"].items():
        file = base.item(root, name)
        if not file.is_file() or base.identify(file) != record:
            raise ValueError("Missing or changed extension file: " + name)
        size += record[0]
    return dict(
        sha256=key,
        previous=original["sha256"],
        external_checked=external,
        files=original["files"] + len(extra["files"]) + 2,
        bytes=size,
    )


def install(destination, root=ROOT):
    """Link the previous runtime and the extension together. Never mutate an older edition."""
    dest = Path(destination).absolute()
    info = verify(root, external=False)
    extra, key = inventory(root)
    if key != info["sha256"] or dest.exists() or dest.is_symlink():
        raise ValueError("Use an unchanged source and a new directory")
    if not dest.parent.is_dir() or dest.parent.stat().st_dev != root.stat().st_dev:
        raise ValueError("Choose an existing parent on the source disk")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".illustrated-") as tmp:
        stage = Path(tmp) / "reader"
        base.install(stage, root)
        for name in (*extra["files"], str(MANIFEST)):
            target = stage / name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.link(base.item(root, name), target, follow_symlinks=False)
        if verify(stage, external=False, expected=key) != info:
            raise ValueError("Unverified installation")
        if dest.exists() or dest.is_symlink():
            raise ValueError("Destination exists")
        stage.rename(dest)
    return info


def main(argv):
    try:
        if len(argv) == 2 and argv[0] == "link":
            result = install(argv[1])
        elif argv and argv[0] == "check" and len(argv) < 3:
            base.check_engine()
            result = verify(expected=argv[1] if len(argv) == 2 else None)
        else:
            print(
                "Usage: python tools/illustrated_port.py check [SHA256] | link NEW_DIR"
            )
            print("Start an installed model with tools/ilm-glyph-studio")
            return 0 if argv in (["-h"], ["--help"]) else 2
        print(json.dumps(result))
        return 0
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        print("Glyph Studio · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
