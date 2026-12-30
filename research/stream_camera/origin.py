"""Pin the two previously unused English collections from the publisher commit.
The files are used locally. This program exports only identities and counts.
"""

from collections import Counter
from hashlib import sha256, sha1
from pathlib import Path
import json
import os

ROOT = Path(".local/stream-v1/stream-camera")
COMMIT = "077771091a3993f5310cabc98f24a41d067c36cf"
URL = (
    "https://raw.githubusercontent.com/modestyachts/squadshifts-website/"
    + COMMIT
    + "/datasets/"
)
PINS = {
    "wiki": ("new_wiki_v1.0.json", 3607393, "8a0b5b0a4a7cb4410835118f9f76f35be2545c2c"),
    "reddit": ("reddit_v1.0.json", 4170330, "6e138f983637ba6a8db9739857c17ee5f1b1497f"),
}


def verify(data, key):
    name, size, oid = PINS[key]
    if (
        len(data) != size
        or sha1(("blob %d" % size).encode("ascii") + b"\0" + data).hexdigest() != oid
    ):
        raise ValueError("Different dataset release")
    return sha256(data).hexdigest()


def original(key):
    data = (ROOT / PINS[key][0]).read_bytes()
    verify(data, key)
    return json.loads(data)["data"]


def main():
    import requests

    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    for key, (name, n, id_) in PINS.items():
        path = ROOT / name
        if not path.exists():
            with requests.get(URL + name, timeout=(12, 25)) as r:
                r.raise_for_status()
                blob = r.content
            verify(blob, key)
            with path.open("xb") as fd:
                fd.write(blob)
        docs = original(key)
        paragraphs = [p for d in docs for p in d["paragraphs"]]
        print(
            key,
            verify(path.read_bytes(), key),
            len(docs),
            len({d.get("title") for d in docs}),
            len(paragraphs),
            sum(len(p["qas"]) for p in paragraphs),
            Counter(len(p["qas"]) for p in paragraphs).most_common(5),
            sorted(docs[0]),
            sorted(paragraphs[0]),
            sorted(paragraphs[0]["qas"][0]),
            flush=True,
        )


if __name__ == "__main__":
    main()
