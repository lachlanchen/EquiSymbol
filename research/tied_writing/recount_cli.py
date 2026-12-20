"""Compare the numerical and discrete fields of individual and batched calls."""

from hashlib import sha256
from pathlib import Path
from collections import Counter
import gzip
import json
import sys

BASE = Path("evidence/stream-v1/tied-writing")
LOCAL = Path(".local/stream-v1")
USER = LOCAL / "tied-writing/user"
RAW = LOCAL / "page-encoder/writing/glyph-law/generation"


def load(path, checksum):
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError("Changed input")
    return json.loads(data)


def items(path, checksum):
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Archive mismatch")
    with gzip.open(path, "rb") as source:
        for line in source:
            yield json.loads(line)


def compare(batch, warm, cold):
    keys = ("action", "logp", "next_bound")
    assert warm["actions"] == cold["actions"]
    actions = warm["actions"]
    old = batch["trace"]
    fields = Counter()
    diff = Counter()
    for a, b in zip(actions, old):
        for key in a.keys() | b.keys():
            if key not in a or key not in b or a[key] != b[key]:
                fields[key] += 1
                if key in keys[1:] and all(
                    isinstance(r.get(key), (float, int)) for r in (a, b)
                ):
                    diff[key] = max(diff[key], abs(a[key] - b[key]))
    visible = batch["answer"] == warm["answer"]["fingerprint"]
    stop = batch["stop"] == warm["stop"]
    return dict(
        n=len(actions),
        original=len(old),
        changes=dict(fields),
        largest=dict(diff),
        same_picture=visible,
        same_stop=stop,
        same_decisions=len(actions) == len(old) and not fields.keys() - set(keys[1:]),
    )


def run(interface, archive):
    watch = load(BASE / "interface.json", interface)
    model = load(BASE / "outputs/tied.json", archive)
    cases = watch["cases"]
    values = {}
    for task in ["printed", "wmt20"]:
        proof = model["tasks"][task]["outputs"][task]
        for i, row in enumerate(
            items(RAW / task / "tied" / (task + ".jsonl.gz"), proof["file"])
        ):
            for q in cases:
                key = q["case"]
                if (
                    key.startswith("news-") != (task == "wmt20")
                    or row["id"] != q["source"]
                ):
                    continue
                if task == "printed" and (
                    row["slot"] or row["view"] != key.split("-")[-1]
                ):
                    continue
                if task == "wmt20":
                    assert i == q["ordinal"]
                assert key not in values
                a = load(USER / key / "result.json", q["result"])
                b = load(USER / ("cold-" + key) / "result.json", q["separate"])
                r = compare(row["reply"], a, b)
                assert (r["same_picture"], r["same_stop"]) == (
                    q["vs_batch"]["output"],
                    q["vs_batch"]["stop"],
                )
                values[key] = r
        assert i + 1 == proof["n"]
    assert len(values) == len(cases) == 14
    counts = {
        k: sum(r[k] for r in values.values())
        for k in ("n", "original", "same_picture", "same_stop", "same_decisions")
    }
    print(counts, Counter(k for row in values.values() for k in row["changes"]))
    proof = dict(
        interface=interface,
        archive=archive,
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        counts=counts,
        rows=values,
    )
    with (BASE / "actions.json").open("x") as out:
        json.dump(proof, out, indent=2, sort_keys=True)
        print(file=out)


if __name__ == "__main__":
    run(*sys.argv[1:])
