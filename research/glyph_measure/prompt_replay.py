"""Post hoc comparison of the earlier and current Focus question paths."""

import collections
import gzip
import hashlib
import json


def source(kind, h, one, two):
    path = ".local/stream-v1/" + kind + "/responses.gz"
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == h
    out = {}
    for raw in gzip.open(path):
        if not (one.encode() in raw or two.encode() in raw):
            continue
        x = json.loads(raw)
        a = x["arm"]
        if (
            x.get("panel", "repeated") != "repeated"
            or a not in (one, two)
            or x["form"] == "book"
        ):
            continue
        key = (a == two, x["id"], x["question"], x["form"])
        assert key not in out
        out[key] = x
    return out


a = source(
    "reading-refocus",
    "9a4c762cf0468cfb0c94af66266152f98de849160e52e611b5f97a9db2a16b9d",
    "original",
    "focus1",
)
b = source(
    "glyph-measure",
    "cfae88d303ff2641dfc4b303667e3d3e09347d86671c85ecf37b49fce31caacd",
    "original",
    "older",
)

assert a.keys() == b.keys()
arr = collections.defaultdict(collections.Counter)
for k, u in a.items():
    v = b[k]
    z = arr[str(k[0]) + " " + k[-1]]
    assert u["media"] == v["media"] and u["prompt"] == v["prompt"]
    z["count"] += 1
    z["gridq"] += int(not v["auto"][1])
    for key in ("question_boxes", "source", "answer_boxes", "interval", "hashes"):
        z[key] += int(u.get(key) != v.get(key))
assert len(a) == 1152 and all(z["gridq"] == z["count"] == 192 for z in arr.values())
print(json.dumps(arr, indent=2, sort_keys=True))
