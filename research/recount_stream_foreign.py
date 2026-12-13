"""Recount complete returns and both-question results from sealed local ledgers."""

import hashlib
import json
import gzip
from pathlib import Path
from collections import Counter


def check():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    folder = Path("evidence/stream-v1/local-vocabulary")
    priv = Path(".local/stream-v1/local-vocabulary/test")

    def verify(path, key):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == key

    def read(f, a, b):
        p = folder / f / "result.json"
        verify(p, a)
        data = json.loads(p.read_bytes())
        q = priv / f / b
        verify(q, data["ledger" if f else "rows"])
        rows = list(map(json.loads, gzip.open(q)))
        assert len({r["id"] for r in rows}) == len(rows)
        return data, rows

    a, r = read(
        "", "77ab77dc9260097fb0455c4e842e8866714a96399af406f0c27a367887349ae0", "validation.jsonl.gz"
    )
    b, s = read(
        "complete", "5250495678b427bd966f808479a327b966eeda7baad8093586665c264043366e", "joined.jsonl.gz"
    )

    tally = Counter()
    byid = {}
    for y in r:
        byid[y["id"]] = y
        w = y["task"] + "." + (y["variant"][:-1] if y["task"] == "reading" else y["variant"])
        for k, v in y["scores"].items():
            hit = v["bytes_ok"] and v["stop"] == "eos" and v["surface"] == y["target"]
            assert hit == v["whole"]
            tally[w, k] += hit
    for (w, k), m in tally.items():
        assert a["tables"]["all"][w]["arms"][k]["whole"] == m
    tally = Counter()
    tracks = {}
    for y in s:
        for k, v in y["scores"].items():
            if y["reused"] and k != "nearest":
                old = byid[y["id"]]["scores"][k]
                assert old["whole"] == v["hit"] and old["surface"] == v["surface"]
            tally[y["variant"], k] += v["hit"]
            tracks.setdefault((k, y["group"]), {})[y["variant"]] = v
    for (w, k), m in tally.items():
        assert b["full"]["performance"][k]["correct"][w] == m
    for name, row in b["full"]["performance"].items():
        assert (
            sum(
                u["different"]["hit"] and u["exchange"]["hit"]
                for (k, g), u in tracks.items()
                if k == name
            )
            == row["both"]
        )
        assert (
            sum(
                u["different"]["surface"] != u["exchange"]["surface"]
                for (k, g), u in tracks.items()
                if k == name
            )
            == row["changed"]
        )
    assert len(r) == 2176 and len(s) == 3920 and len(tracks) == 7840
    print("Verified", len(r), len(s), len(tracks))


if __name__ == "__main__":
    check()
