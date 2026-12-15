"""Why the same visual control gives different totals on long sources."""

from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json

ROOT = Path("stream-v1/page-encoder")
PLACE = Path("evidence") / ROOT / "extent-free"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def raw(path, seal):
    assert digest(path) == seal
    with gzip.open(path, "rt") as rows:
        yield from map(json.loads, rows)


def load(folder, seal, name, attribute, arms):
    published = Path("evidence") / ROOT / folder
    place = Path(".local") / ROOT / folder
    result = published / "result.json"
    assert digest(result) == seal
    report = json.loads(result.read_bytes())
    freeze = published / "freeze.json"
    assert report["freeze"] == digest(freeze)
    answers = json.loads(freeze.read_bytes())["files"]["answers.gz"]

    def key(row):
        return row["collection"], row["lang"], row["index"]

    values = {key(row): row for row in raw(place / name, report[attribute])}
    assert len(values) == 3283
    out = {}
    for row in raw(place / "replies" / "answers.gz", answers):
        k = key(row)
        g = values[k]
        a = row[arms]["more"]
        what = row["condition"]
        assert (*k, what) not in out
        out[(*k, what)] = (
            row["question"],
            row["page"],
            row["sizes"],
            a["left"],
            a["right"],
            a["picture"],
            a["stop"],
            g[what]["more"]["exact"],
        )
    assert len(out) == 6566
    return out


def main():
    if not __debug__:
        raise ValueError("Assertions required")
    seals = [
        "234809bf90cbb8cce1154cab11a8b4377bf5412fda2ec4104e376829daee1a6a",
        "ca19faf974d9f61fe84f8e625f4f8703efc6a46b6930dfb40360fe0faa3c16ce",
    ]
    one = load("extent-free", seals[0], "grades.gz", "private", "answers")
    two = load("glance/landmarks", seals[1], "judgments.gz", "ledger", "arms")
    assert one.keys() == two.keys()
    totals = defaultdict(Counter)
    for k, a in one.items():
        b = two[k]
        assert a[:3] == b[:3]
        long = sum(a[2]) > 960
        same = a[3:5] == b[3:5]
        assert long or a == b
        assert not same or a == b
        totals["/".join((k[0], k[1], k[-1], "long" if long else "single"))].update(
            n=1,
            address_changed=int(not same),
            pixels_changed=int(a[5] != b[5]),
            global_only=int(a[7] and not b[7]),
            aligned_only=int(b[7] and not a[7]),
            both=int(a[7] and b[7]),
        )
    result = dict(
        source=digest(Path(__file__)),
        global_result=seals[0],
        aligned_result=seals[1],
        rows=len(one),
        groups=totals,
    )
    with (PLACE / "controls.json").open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    print({k: dict(v) for k, v in totals.items() if v["address_changed"]})


if __name__ == "__main__":
    main()
