"""Recount printed decisions and reads separately from exact article-level credit."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from research.stream_legend import write

LIVE = Path("evidence/stream-v1/page-encoder/writing")
RAW = Path(".local/stream-v1/page-encoder/writing")
PUB = LIVE / "direction"
PRIVATE = RAW / "direction"
ARMS = ["first", "uniform", "last"]
CASES = 1024


def data(p, pin):
    b = p.read_bytes()
    if not __debug__ or sha256(b).hexdigest() != pin:
        raise ValueError(p)
    return b


def doc(p, pin):
    return json.loads(data(p, pin))


def items(p, pin):
    return (json.loads(row) for row in gzip.decompress(data(p, pin)).splitlines())


def run(pin):
    r = doc(PUB / "result.json", pin)
    a = r["tables"]["articles"]
    ids = defaultdict(dict)
    for j in items(PRIVATE / "assessment.jsonl.gz", r["ledger"]):
        k = j["id"]
        side, tag = j["tag"].split("/")
        assert j["unit"] == k // 4 and side == ("en" if k % 4 < 2 else "zh")
        assert tag not in ids[k]
        ids[k][tag] = j["grades"]
    assert sorted(ids) == list(range(CASES))
    assert {tuple(sorted(x)) for x in ids.values()} == {("intact", "reverse", "substitute")}
    groups = {}
    for label, ref in a.items():
        side, tag = label.split("/")
        selected = [k for k in ids if side == "all" or side == ("en" if k % 4 < 2 else "zh")]
        assert len(selected) == ref["n"]
        if tag != "joint":
            for arm, row in ref["scores"].items():
                for name, n in row.items():
                    assert n == sum(int(ids[k][tag][arm][name]) for k in selected), (label, arm, name)
            continue
        vals = {}
        for arm, n in ref["counts"].items():
            hits = [all(t[arm]["main"] for t in ids[k].values()) for k in selected]
            assert sum(hits) == n
            vals[arm] = np.array(hits, dtype="i4").reshape(256, -1)
        sample = np.random.default_rng(8123454).integers(256, size=(10000, 256))
        for name, change in ref["changes"].items():
            left, right = name.split("-")
            d = vals[left] - vals[right]
            delta = d.mean(1)
            assert (
                change["delta"] == d.mean()
                and int((d > 0).sum()) == change["positive"]
                and int((d < 0).sum()) == change["negative"]
            )
            assert np.array_equal(np.quantile(delta[sample].mean(1), [0.025, 0.975]), change["interval"])
        groups[label] = dict(counts=ref["counts"], comparisons=len(ref["changes"]))
    digest = r["bindings"]["pins"]
    output = {}
    for arm in ARMS:
        annotation = doc(PUB / arm / "interpretation.json", digest[arm])
        lock = annotation["bindings"]["pins"][arm]
        emit = doc(PUB / arm / "freeze.json", lock)
        info = doc(PUB / arm / "illustrated.json", emit["suites"]["illustrated"])
        rep = annotation["outputs"]["illustrated"]
        active = items(PRIVATE / arm / "illustrated.jsonl.gz", info["outputs"])
        interpreted = items(PRIVATE / arm / "illustrated.read.jsonl.gz", rep["sha256"])
        base = doc(LIVE / "generation" / "freeze.json", emit["bind"]["parent"])
        past = doc(LIVE / "generation" / "illustrated.json", base["suites"]["illustrated"])
        old = items(RAW / "generation" / "illustrated.jsonl.gz", past["outputs"])
        dif = Counter()
        pairs = set()
        for raw, read, previous in zip(active, interpreted, old, strict=True):
            key = raw["uid"]
            assert key == read["uid"] == previous["uid"] and key not in pairs
            k, tag = key.split("/")
            assert tag in ids[int(k)]
            pairs.add(key)
            src, was = raw["call"], previous["call"]
            assert src["page"] == was["page"] and src["answer"] == read["answer"]["reader"]["hash"]
            expose = any(t["width"] >= 4 and t["verb"] == 1 for t in src["trace"][:-1])
            assert read["exposed"] == expose and read["identical"] == (
                src["answer"] == was["answer"] and src["stop"] == was["stop"]
            )

            def arrow(row):
                return [(t["verb"], t.get("begin"), t.get("end")) for t in row["trace"]]

            dif.update(
                exposed=int(expose),
                whole_same=int(raw == previous),
                ended=int(src["stop"] == "eos"),
                same_ink=int(src["answer"] == was["answer"]),
                same_decisions=int(arrow(src) == arrow(was)),
                changed_lifts=int(
                    [t for t in arrow(src) if t[0] == 1] != [t for t in arrow(was) if t[0] == 1]
                ),
            )
        assert len(pairs) == 3072
        assert (
            dif["exposed"] == rep["counts"]["eligible"]
            and dif["whole_same"] == rep["counts"]["exact_records"]
        )
        assert dif["same_ink"] == rep["counts"]["unchanged_pixels"]
        output[arm] = dict(details=dict(dif), original=past["outputs"], raw=info["outputs"], record=lock)
    return dict(
        result=pin, groups=groups, raw=output, script=sha256(Path(__file__).read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    answer = run(sys.argv[1])
    dest = PUB / "recount.json"
    write(dest, answer)
    print(sha256(dest.read_bytes()).hexdigest())
