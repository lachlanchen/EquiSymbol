"""Read the named data release without exporting any of the forms or annotations."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import subprocess
import json
import os
import sys

HERE = Path("evidence/stream-v1/form-queries")
PRIVATE = Path(".local/stream-v1/form-queries")
RAW = PRIVATE / "raw"
LANGUAGES = ("zh", "ja", "fr", "es", "it", "de", "pt")
BASE = "https://github.com/doc-analysis/XFUND/releases/download/v1.0/"
RELEASE = "https://api.github.com/repos/doc-analysis/XFUND/releases/tags/v1.0"


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def hashes(key):
    return {k: sha(RAW / k) for k in names(key)}


def names(key):
    if key not in ("train", "val"):
        raise ValueError(key)
    return [f"{lang}.{key}.{ext}" for ext in ("json", "zip") for lang in LANGUAGES]


def download(url, path, size=None):
    if not path.is_file():
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--max-time",
                "300",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-o",
                str(temp),
                url,
            ],
            check=True,
        )
        if size and temp.stat().st_size != size:
            raise ValueError("Short transfer")
        temp.replace(path)
    if size and path.stat().st_size != size:
        raise ValueError(f"Recheck {path.name}")


def fetch(key):
    RAW.mkdir(parents=True, exist_ok=True)
    info = RAW / "publisher.json"
    download(RELEASE, info)
    release = load(info)
    assert release["id"] == 43871032 and release["tag_name"] == "v1.0"
    files = {x["name"]: x for x in release["assets"]}
    assert set(files) == set(names("train") + names("val"))
    for name in names(key):
        record = files[name]
        assert record["browser_download_url"] == BASE + name
        download(BASE + name, RAW / name, record["size"])
        print(name, record["size"], sha(RAW / name), flush=True)
    receipt = HERE / "materials.json"
    if receipt.exists():
        assert hashes(key) == load(receipt)["files"][key]


if __name__ == "__main__":
    os.umask(0o077)
    fetch(*sys.argv[1:])
