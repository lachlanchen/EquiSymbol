"""Check that the complete replay begins with all the records from the interrupted run."""

from hashlib import sha256
from pathlib import Path
import json
import gzip
from sys import argv

w = Path(".local/stream-v1/tied-writing")
e = Path("evidence/stream-v1/tied-writing")


def digest(raw):
    return sha256(raw).hexdigest()


def read(name, sha):
    raw = name.read_bytes()
    if digest(raw) != sha:
        raise ValueError("unrecognized archive")
    return raw


receipt, spacing, first = argv[1:]
meta = json.loads(read(e / "reading.json", receipt))
read(e.parent / "visual-reading/spacing.json", spacing)
a = gzip.decompress(read(w / "attempts/bare.jsonl.gz", first))
b = gzip.decompress(read(w / "reading.jsonl.gz", meta["ledger"]))
assert (
    b.startswith(a)
    and len(a.splitlines()) == 100
    and len(b.splitlines()) == 512 == meta["documents"]
)
print(
    json.dumps(
        dict(
            reading=receipt,
            spacing=spacing,
            initial_gzip=first,
            initial_rows=100,
            prefix_bytes=len(a),
            prefix_sha256=digest(a),
            byte_identical=b.startswith(a),
            rows=512,
            code=digest(Path(__file__).read_bytes()),
        ),
        indent=2,
    )
)
