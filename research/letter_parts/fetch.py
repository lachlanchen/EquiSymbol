"""Materialize only official training splits and their attribution files.

The Git blob identities were recorded from the publisher at tag r2.16.
Skip verified local files rather than fetching a second copy.
"""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

RELEASES = [
    {
        "name": "UD_German-GSD",
        "tag": "de_gsd",
        "branch": "r2.16",
        "file": "de_gsd-ud-train.conllu",
        "git": "9d2f5124449fc1b4ca34be17857c16e84a36bac2",
        "readme": "3d4f74f4aba93eb5ad94715dd7e2987fe16d0207",
        "license": "9af2e0b2f73cf29fe1f60cb6376b176d9c2ba846",
    },
    {
        "name": "UD_Spanish-GSD",
        "tag": "es_gsd",
        "branch": "r2.16",
        "file": "es_gsd-ud-train.conllu",
        "git": "d3d4a1dc5fa06d35c83fc2c1945b44dc36a8955f",
        "readme": "6a8bcfea8b2860da7953d97f92282fc6a4028b36",
        "license": "9af2e0b2f73cf29fe1f60cb6376b176d9c2ba846",
    },
    {
        "name": "UD_Vietnamese-VTB",
        "tag": "vi_vtb",
        "branch": "r2.16",
        "file": "vi_vtb-ud-train.conllu",
        "git": "b9770becafcda80e7dd432151c19e65ed4fff852",
        "readme": "122dbbc67d42e76bf59446b2ce569bd3aa5b1f40",
        "license": "410c7bb01820c06bc0d42b04c01687491ce2dc5c",
    },
]
HOME = Path(".local/stream-v1/materials/letter-parts")


def fingerprint(raw):
    # Git hashes include the object type and the decimal length.
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def files():
    for doc in RELEASES:
        for entry, name in (
            ("git", doc["file"]),
            ("readme", "README.md"),
            ("license", "LICENSE.txt"),
        ):
            folder = doc["name"]
            where = f'https://raw.githubusercontent.com/UniversalDependencies/{folder}/{doc["branch"]}/{name}'
            yield HOME / folder / name, where, doc[entry]


def fetch():
    os.umask(0o077)
    for filename, url, expected in files():
        filename.parent.mkdir(parents=True, exist_ok=True)
        if filename.is_symlink():
            raise ValueError("Expected a regular file")
        if not filename.exists():
            with urlopen(url, timeout=60) as response:
                raw = response.read(48 << 20)
            if fingerprint(raw) != expected:
                raise ValueError(f"Unexpected source at {url}")
            with NamedTemporaryFile(dir=filename.parent) as tmp:
                tmp.write(raw)
                tmp.flush()
                os.link(tmp.name, filename)
        data = filename.read_bytes()
        if fingerprint(data) != expected:
            raise ValueError(f"Unexpected contents {filename.name}")
        print(filename.name, len(data), hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    fetch()
