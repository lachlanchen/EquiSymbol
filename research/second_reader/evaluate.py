"""Review frozen, authenticated outputs. No model imports or fresh predictions."""

import os
import sys
from pathlib import Path
from zipfile import ZipFile
from collections import Counter

from research.screen_energy import study as s
from research.visual_dialogue import common as c
from .policy import ARMS, B, SEED, redirect, replicas, summarize

NAME = "second-reader"
R = Path("research/second_reader")
A = c.BASE / NAME
W = c.HOME / NAME
PLAN = "442b3bf771994b9ee740e3fee49f3469192e62a36a41e20e12713d8ee2db176e"
RESULT = A / "result.json"
BEFORE = "a953ee4abc772617535eb6371a508931e633d5f0183213164b0a143a9d42694e"
FILES = "81c7fd201026b8ad2f2775e3141ddbea62f886412cc265a30b7605b851e74763"


def compare(first, last):
    n = Counter()
    for a, b in zip(first, last, strict=True):
        assert a["ref"] == b["ref"] and a["part"] == b["part"]
        x, y = ({k: v for k, v in z.items() if k != "ns"} for z in [a, b])
        n["same"] += int(x == y)
        n["reply"] += int(x["reply"] == y["reply"])
        n["n"] += 1
        n["elapsed_first_ns"] += a["ns"]
        n["elapsed_retained_ns"] += b["ns"]
    return dict(n)


def attempt(receipt):
    d = s.W / "attempt-1"
    a = c.consume(d / "lines.jsonl.gz", BEFORE)
    b = s.rows(receipt, "lines.jsonl.gz")
    results = compare(a, b)
    with ZipFile(c.check(d / "strips.zip", FILES)) as x, ZipFile(
        s.file(receipt, "strips.zip")
    ) as y:
        names = set(x.namelist()) | set(y.namelist())
        assert len(x.namelist()) == len(set(x.namelist())) and len(y.namelist()) == len(
            set(y.namelist())
        )
        physical = Counter()
        for key in names:
            old = key in x.NameToInfo
            new = key in y.NameToInfo
            if old and new:
                assert x.read(key) == y.read(key)
            physical[
                "same" if old and new else "first_only" if old else "last_only"
            ] += 1
        results["media"] = dict(physical)
    results.update(original_file_sha256=BEFORE, original_media_sha256=FILES)
    return results


def key(row):
    return (row["part"], row["position"], row["slot"], row["view"])


def trials(closure):
    streams = {}
    for name in ("lines", *ARMS):
        sealed = s.read("seal-" + name, closure["seals"][name])
        digest = closure["emissions"][name]
        assert sealed["verified"] and sealed["emission"] == digest
        receipt = s.read(name, digest)
        assert receipt["render"] == closure["render"]
        if name == "lines":
            prior = attempt(receipt)
        stream = streams[name] = {}
        for row in s.rows(receipt, name + ".jsonl.gz"):
            if row["part"] == "warm":
                continue
            k = key(dict(row["ref"], part=row["part"]))
            assert k not in stream
            stream[k] = row
    assert streams["lines"].keys() == streams["8b"].keys() == streams["2b"].keys()
    selected = {}
    for k, a in streams["lines"].items():
        review = redirect(a["reply"], a["trace"])
        same = {}
        assert k[0] in ("intact", "other")
        for name in ARMS:
            b = streams[name][k]
            assert a["ref"] == b["ref"]
            same[name] = bool(
                a["reply"]["stop"] == "complete"
                and b["reply"]["stop"] in ("eos", "complete")
                and a["reply"]["text"]
                and a["reply"]["text"].strip()
                and a["reply"]["text"] == b["reply"]["text"]
            )
        selected[k] = dict(key=k, review=review, same=same)
    return selected, streams, prior


def join(report, selected, streams):
    rows = []
    matched = {}
    for r in s.rows(report, "scores.jsonl.gz"):
        k = key(r)
        selection = selected.pop(k)
        for name, data in streams.items():
            source = data[k]
            answer = source["reply"]
            metric = r["arms"][name]
            for field in ("id", "slot", "position", "view", "corpus"):
                assert source["ref"][field] == r[field]
            assert metric["ns"] == source["ns"] and metric["stop"] == answer["stop"]
            assert bool(metric["answered"]) == bool(
                answer["stop"] in ("eos", "complete")
                and answer["text"]
                and answer["text"].strip()
            )
            assert 0 <= metric["f1"] <= 1
        row = dict(r, **selection)
        m = matched.setdefault(row["position"], dict())
        assert (row["corpus"], row["cluster"]) == m.setdefault(
            "identity", (row["corpus"], row["cluster"])
        )
        if row["slot"] == 0 and row["view"] == "phone":
            m[row["part"]] = row["review"]
        rows.append(row)
    assert not selected and len(matched) * 5 == len(rows)
    cross = Counter(
        ("send" if a["intact"] else "keep") + "_" + ("send" if a["other"] else "keep")
        for a in matched.values()
    )
    return rows, dict(cross)


def main(pin):
    t = c.start()
    os.umask(0o077)
    assert not RESULT.exists() and os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    assert int(c.cost(t)["memory.max"]) <= 3 << 30
    W.mkdir(exist_ok=True, mode=0o700)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    bindings = c.pins(
        [
            R / "__init__.py",
            R / "policy.py",
            R / "evaluate.py",
            s.R / "study.py",
            "research/ink_span/study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PLAN),
            c.check(s.path("check"), pin),
            s.A / "attempt.md",
        ]
    )
    checked = s.read("check", pin)
    assert checked["verified"]
    report = s.read("result", checked["result"])
    closure = s.read("closure", report["closure"])
    assert closure["verified"] and set(closure["emissions"]) == {"lines", "8b", "2b"}
    choices, streams, prior = trials(closure)
    # Decisions are written before loading the quality matrix.
    name = "dispatch.jsonl.gz"
    fp = c.rows(W / name, list(choices.values()))
    assert list(c.consume(W / name, fp)) == c.orjson.loads(
        c.orjson.dumps(list(choices.values()))
    )
    rows, cross = join(report, choices, streams)
    assert checked["calls"] == 3 * len(rows)
    index = replicas(rows)
    outcomes = {a: summarize(rows, a, index) for a in ARMS}
    c.verify(bindings)
    cost = c.cost(t)
    assert int(cost["memory.swap.peak"]) == 0
    doc = dict(
        stage="result",
        bindings=bindings,
        check=pin,
        result=checked["result"],
        verified=True,
        seed=SEED,
        replicates=B,
        n=len(rows),
        dispatch_changes=cross,
        attempt=prior,
        methods=outcomes,
        decision=outcomes["8b"]["eligible"],
        cost=cost,
        files={name: fp},
    )
    digest = c.save(RESULT, doc)
    assert c.read(RESULT, digest) == doc
    print("result", digest)


if __name__ == "__main__":
    main(sys.argv[1])
