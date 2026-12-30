"""Compare sealed records recursively. No model, image decoder or reference join."""

from collections import Counter
import gzip
import json
from hashlib import sha256
from pathlib import Path
from math import isfinite


WORK = Path(".local/stream-v1/parallel-stories")
ROOT = Path("evidence/stream-v1/parallel-stories")
NEW = "bd6394d64a40fd07a34a214c3effbc35127a8072cad68fdb22c47aa71b4d047b"
PRIOR = "9a7e743141b0b339feec2abcf9730810e42402a81efc428682c84728ac459c85"


def compare(a, b, path=""):
    if type(a) is not type(b):
        raise ValueError(f"Changed type at {path}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"Changed fields at {path}")
        for k in sorted(a):
            yield from compare(a[k], b[k], path + "." + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"Changed length at {path}")
        for left, right in zip(a, b, strict=True):
            yield from compare(left, right, path + "[]")
    elif a != b:
        if not isinstance(a, float) or not isfinite(a) or not isfinite(b):
            raise ValueError(f"Changed value at {path}")
        yield path, abs(a - b)


def load(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"File changed: {path}")
    return data


def main():
    old = json.loads(load(ROOT / "read.json", PRIOR))
    new = json.loads(load(ROOT / "delivery.json", NEW))
    address = new["first_nonempty"]
    name = "delivery/returned.jsonl.gz"
    rows = load(WORK / name, old["files"][name])
    row = next(
        item
        for item in map(json.loads, gzip.decompress(rows).splitlines())
        if item.get("artifacts", {}).get("summary", {}).get("marks")
    )
    assert all(row[k] == v for k, v in address.items())
    first = row["artifacts"]
    second = json.loads(
        load(WORK / "fresh/trace.json", new["files"]["fresh/trace.json"])
    )
    differences = list(compare(first["record"], second))
    assert new["checks"]["trace"] == (not differences)
    assert all(k.startswith(".controls.") for k, d in differences)
    for name, tag in {**first["files"], "index.html": first["display"]}.items():
        load(WORK / "fresh" / name, tag)
    assert first["record"]["answer"] == second["answer"]
    result = dict(
        read=PRIOR,
        delivery=NEW,
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        unchanged=[
            "input marks",
            "output marks",
            "rendered card",
            "language actions",
            "language scores",
            "integer and string fields",
        ],
        complete_equal=not differences,
        fields=dict(Counter(k for k, d in differences)),
        differences=len(differences),
        max_abs=max((d for k, d in differences), default=0),
        qualified=new["qualified"],
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
