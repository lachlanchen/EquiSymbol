"""Authenticate the public LogiQA 2.0 Chinese source objects."""

from hashlib import sha1, sha256
import os
from pathlib import Path
from urllib.request import urlopen

REF = "6b85c9fc3e9de92c6f158e41b292337ef8a70ad9"
OBJECTS = {
    "train": ("f820071d631bfb06a829a110a6c4b9b74928a152", 9581270),
    "test": ("ce60bb1aa0769209dc6e3ac782018b9683274ece", 1182510),
    "dev": ("b79bc52ac4c9df5131116b03a8a3f5c10d8e769a", 1202597),
}


def fetch(split):
    expected, n = OBJECTS[split]
    dest = Path(".local/stream-v1") / (
        "candidate-feedback" if split == "dev" else "reading-cycle"
    )
    dest.mkdir(parents=True, mode=0o700, exist_ok=True)
    if dest.is_symlink() or dest.stat().st_mode & 0o077:
        raise PermissionError(dest)
    p = dest / (split + "_zh.txt")
    if not p.exists():
        with urlopen(
            f"https://raw.githubusercontent.com/csitfun/LogiQA2.0_Chinese/{REF}/{p.name}",
            timeout=85,
        ) as r:
            blob = r.read(n + 1)
    else:
        blob = p.read_bytes()
    if len(blob) != n or sha1(b"blob %d\0" % n + blob).hexdigest() != expected:
        raise ValueError("Unexpected publisher object")
    if not p.exists():
        with p.open("xb") as out:
            out.write(blob)
    return p, sha256(blob).hexdigest()


if __name__ == "__main__":
    os.umask(0o077)
    for split in OBJECTS:
        print(*fetch(split), flush=True)
