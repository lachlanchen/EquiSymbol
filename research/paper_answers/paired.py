"""Summarise five-region gains and losses over one region, on the signed roster."""

import json
import gzip
from hashlib import sha256
from pathlib import Path
from statistics import fmean

P = Path("evidence/stream-v1/paper-answers")
W = Path(".local/stream-v1/paper-answers")
RESULT = "fbdc06d8052ffd37389f79633cd1137be6f5570d932844a772b9f461a3e4481e"
CHECK = "a761f249add32a8d067dd71c014cd666278cf205c67a961096e469138b93fb75"


def read(path, pin):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == pin
    return data


def changes(rows, stat):
    delta = [r["anchor"]["several"][stat] - r["anchor"]["one"][stat] for r in rows]
    return dict(
        gains=sum(x > 0 for x in delta),
        losses=sum(x < 0 for x in delta),
        delta=fmean(delta),
    )


def verify():
    result = json.loads(read(P / "result.json", RESULT))
    check = json.loads(read(P / "check.json", CHECK))
    assert check["verified"] and check["result"] == RESULT
    data = gzip.decompress(
        read(W / "comparison.jsonl.gz", result["files"]["comparison.jsonl.gz"])
    )
    entries = [json.loads(z) for z in data.splitlines()]
    table = {}
    for split, doc in result["groups"].items():
        local = [e for e in entries if e["group"] == split]
        by = {}
        for label in ("rank", "route", "kind"):
            output = {}
            for key, part in doc[label].items():
                rows = [
                    r
                    for r in local
                    if (r["info"]["several"]["route"] if label == "route" else r[label])
                    == key
                ]
                assert len(rows) == part["total"]
                output[key] = dict(
                    n=len(rows),
                    **{
                        name: changes(rows, name)
                        for name in ("f1", "exact", "supported")
                    },
                )
            for stat, x in doc["anchor"]["contrasts"]["one"].items():
                if stat not in ("f1", "exact", "supported"):
                    continue
                for k in ("gains", "losses"):
                    assert sum(t[stat][k] for t in output.values()) == x[k]
            by[label] = output
        table[split] = by
    print(
        json.dumps(
            dict(result=RESULT, verification=CHECK, groups=table),
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    verify()
