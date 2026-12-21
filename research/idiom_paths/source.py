"""Source-only access to the ChID competition edition. Never download the keys here."""

from __future__ import annotations
from pathlib import Path
import hashlib
import re
from tempfile import NamedTemporaryFile
import os
import sys
import requests
from research.visual_dialogue import common as c

PUBLIC = Path("evidence/stream-v1/idiom-paths")
HERE = Path("research/idiom_paths")
HOME = Path.home() / ".cache/equisymbol/idiom-paths"
PLAN = "3720956a3bae7ea67dd1d9973ad3c4f7cd68382849a432f8eb845a71d47e35c0"
EDITION = "ad81055dc83b8c4838259d4ad084956e8987f5e9faf93ca0d34f28cadcdd6477"
GROUPS = ("dev", "out")
MASK = re.compile(r"#idiom[0-9]+#")


def compare_blob(raw, spec):
    n, digest = spec

    def git_object(content):
        return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()

    stamp = hashlib.sha256(raw).hexdigest()
    # Out exceeds the repository's LFS threshold. Reconstruct the exact
    # committed pointer from the payload while keeping the original Git pin.
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{stamp}\nsize {n}\n".encode()
    if len(raw) != n or digest not in (git_object(raw), git_object(pointer)):
        raise ValueError("Different publisher object")
    return stamp


def packet(split):
    if split not in GROUPS:
        raise ValueError("Development and Out sources only")
    name = split + ".txt"
    source = c.read(PUBLIC / "edition.json", EDITION)
    path = HOME / name
    if path.exists():
        return compare_blob(path.read_bytes(), source["files"][name])
    url = "/".join(
        (source["source"], "resolve", source["commit"], source["folder"], name)
    )
    with requests.get(url, timeout=(10, 90)) as r:
        r.raise_for_status()
        data = r.content
    pin = compare_blob(data, source["files"][name])
    with NamedTemporaryFile(dir=HOME) as w:
        w.write(data)
        w.flush()
        os.fsync(w.fileno())
        os.link(w.name, path)
    return pin


def main(plan, edition):
    if (plan, edition) != (PLAN, EDITION):
        raise ValueError("Invalid source release")
    c.check(PUBLIC / "protocol.md", PLAN)
    HOME.mkdir(exist_ok=True, mode=0o700, parents=True)
    if HOME.stat().st_mode & 0o077:
        raise PermissionError(HOME)
    for split in GROUPS:
        print(split, packet(split), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
