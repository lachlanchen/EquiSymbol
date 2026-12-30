"""Check the additional small cross-device comparison on already frozen rows."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import gzip
import json

p = Path("evidence/stream-v1/quick-reading")
result = (p / "result.json").read_bytes()
assert (
    sha256(result).hexdigest()
    == "57158d738a27abb46af3f2afa1cbee1ba2fef2adfa00bc1f255e4b4cac6681e2"
)


def matched(device):
    name = p / (device + ".json")
    assert (
        sha256(name.read_bytes()).hexdigest()
        == json.loads(result)["bindings"][str(name)]
    )
    info = json.loads(name.read_bytes())
    path = Path(".local/stream-v1/quick-reading") / info["file"]
    assert sha256(path.read_bytes()).hexdigest() == info["sha"]
    with gzip.open(path) as lines:
        rows = {}
        for batch in map(json.loads, lines):
            if batch["rep"] > 0:
                continue
            for r in batch["calls"]:
                key = batch["arm"], batch["view"], r["call"]
                assert key not in rows
                rows[key] = r
    return rows


def main():
    cpu = matched("cpu")
    gpu = matched("gpu")
    for arm in ("eager", "deferred", "indexed"):
        errors = Counter()
        delta = []
        for key, x in cpu.items():
            if key[0] != arm:
                continue
            y = gpu[key]
            for field in ("output", "details", "inserted", "length", "error"):
                errors[field] += int(x.get(field) != y.get(field))
            if "cuts" in x and "cuts" in y:
                errors["cuts"] += int(x["cuts"] != y["cuts"])
            delta.append(abs(x["probability"] - y["probability"]))
        assert len(delta) == 84
        print(arm, errors, max(delta), sum(d > 1.0e-5 for d in delta))


if __name__ == "__main__":
    main()
