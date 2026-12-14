"""Download a fixed, checksum-verified subset of the XML. No images or models executed."""

from collections import defaultdict
import json
import re
import sys
import time
from urllib.request import Request, urlopen
from pathlib import Path
from hashlib import sha1, sha256
from tempfile import NamedTemporaryFile

DESIGN = "0988fce5e0cb7faca44b92e56f34035d99b1e532f4df9ff04a868737aa7bf7c1"
TREE = "0b4ca8cb497222f4699c1e0ed4c975f9f279cb458723a22b92cd8b3e6b049437"
REPO = "7a838f655fbcc8232caccf9c155857e658452779"
BASE = Path(".local/stream-v1/materials/cbeta")
HOME = Path(".local/stream-v1/open-print/neighbors/")
PUBLIC = Path("evidence/stream-v1/open-print/neighbors/")
HERE = "research/fetch_stream_neighbors.py"


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def plan():
    assert __debug__ and checksum(PUBLIC / "design.md") == DESIGN
    p = BASE / "editions.json"
    assert checksum(p) == TREE
    tree = json.loads(p.read_text())
    head = json.loads((BASE / "index.json").read_text())
    assert head["sha"] == REPO and not tree["truncated"]
    assert next(r["sha"] for r in head["tree"] if r["path"] == "T") == tree["sha"]
    earlier = json.loads((BASE / "source.json").read_text())
    old = {r["path"] for r in earlier}
    assert len(old) == 19 and all(r in tree["tree"] for r in earlier)
    by = defaultdict(list)
    for row in tree["tree"]:
        k = row["path"]
        if k in old or row["type"] != "blob" or not k.endswith(".xml") or row["size"] > 12 * 1024**2:
            continue
        assert re.fullmatch("T[0-9][0-9]/[A-Za-z0-9_.-]+[.]xml", k)
        if 1 <= int(k[1:3]) <= 85:
            by[k[:3]].append(row)
    for rows in by.values():
        rows.sort(key=lambda item: (-item["size"], item["path"]))
    return [[by[v][i] for v in sorted(by) if len(by[v]) > i] for i in range(3)]


def validate(row, data):
    digest = sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if row["size"] != len(data) or digest != row["sha"]:
        raise ValueError("Wrong XML object at " + row["path"])
    return data


def local(row):
    return BASE / "neighbors" / row["path"]


def get(row):
    dest = local(row)
    if dest.exists():
        return validate(row, dest.read_bytes())
    url = "https://raw.githubusercontent.com/cbeta-org/xml-p5/" + REPO + "/T/" + row["path"]
    for i in range(5):
        try:
            req = Request(url, headers={"User-Agent": "EquiSymbol-local-research/1.0"})
            with urlopen(req, timeout=60) as r:
                data = validate(row, r.read(row["size"] + 1))
            break
        except (OSError, ValueError) as exc:
            print("fetch", row["path"], i, type(exc).__name__, str(exc)[:100], flush=True)
            if i == 4:
                raise
            time.sleep(2**i)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(dest)
    return data


def fetch(rows):
    total = 0
    for i, row in enumerate(rows):
        total += len(get(row))
        print(i + 1, len(rows), row["path"], total, flush=True)


if __name__ == "__main__":
    # Later rounds are requested by the roster only if it has too few close positions.
    if sys.argv[1:] != [DESIGN]:
        raise ValueError("provenance")
    fetch(plan()[0])
