"""Post hoc attribution of repeated-record failures and sensitivity to length caps."""

from __future__ import annotations

from collections import Counter
from statistics import median
from pathlib import Path
import json
import gzip
import hashlib

HERE = Path("evidence/stream-v1/evidence-geometry")
PRIVATE = Path(".local/stream-v1/evidence-geometry")
RESULT = "61e74b636d3abfae20b8b165fe8b0aa3aab19f588e60121e69cc01041e992fe5"


def checked(f, pin):
    if hashlib.sha256(f.read_bytes()).hexdigest() != pin:
        raise ValueError(f)
    return f


def rows(file, pin):
    with gzip.open(checked(PRIVATE / file, pin), "rt") as f:
        return [json.loads(s) for s in f]


def measure(prices):
    return dict(calls=len(prices), median_ms=median(prices) / 1e6, seconds=sum(prices) / 1e9)


def subset(pairs):
    if not pairs:
        return dict(events=0)
    out = {}
    for a in ("qwen", "bound", "posterior"):
        times = [[v["ns"] for v in group[a]["timing"]] for group in pairs]
        assert all(len(t) == 3 for t in times)
        costs = measure([x for t in times for x in t])
        costs["median_pass_s"] = median(sum(draw) for draw in zip(*times, strict=True)) / 1e9
        costs["correct"] = sum(int(group[a]["exact" if a == "qwen" else "spelling"]) for group in pairs)
        out[a] = costs
    return dict(
        events=len(pairs),
        methods=out,
        ratio_pass=out["qwen"]["median_pass_s"] / out["bound"]["median_pass_s"],
        ratio_median=out["qwen"]["median_ms"] / out["bound"]["median_ms"],
    )


def run():
    r = json.loads(checked(HERE / "result.json", RESULT).read_text())
    n = json.loads(checked(HERE / "fresh-freeze.json", r["native"]).read_text())
    g = json.loads(checked(HERE / "generator.json", r["generator"]).read_text())
    assert g["bindings"]["deployment"] == r["native"]
    first = rows("fresh/calls.gz", n["files"]["calls.gz"])
    times = rows("fresh/clock.gz", n["files"]["clock.gz"])
    ref = rows("generator.jsonl.gz", g["answers"])
    refs = rows("generator-clock.jsonl.gz", g["timings"])
    table = rows("fresh-scores.gz", r["ledger"])
    assert len(first) == 5712 and len(times) == 1536 and len(table) == 357 and len(ref) == 2142
    assert len(refs) == 768 and all(t["verified"] and t["difference"] is None for t in refs)
    by_arm = {k: [s for s in first if s["camera"] == k] for k in ("bound", "posterior")}
    events = []
    counts = Counter()
    for t in times:
        arm = t["camera"]
        a = by_arm[arm][t["index"]]
        assert a["clock"] and t["ns"] >= t["physical"] > 0
        counts[arm] += 1
        if not t["verified"]:
            x = a["reply"]
            y = t["difference"]
            fields = sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k))
            assert fields == ["score"] and x.keys() == y.keys()
            events.append(
                dict(
                    arm=arm,
                    collection=a["key"],
                    view=a["format"],
                    sweep=t["sweep"],
                    position=t["index"],
                    keys=fields,
                    absolute=abs(x["score"] - y["score"]),
                )
            )
        else:
            assert t["difference"] is None
    assert counts == {"bound": 768, "posterior": 768}
    outputs = {}
    for v in ("sans", "serif"):
        m = {a["id"]: a["scores"] for a in table}
        pairs = []
        for t in ref:
            if t["format"] != v or not t["clock"] or t["key"] not in ("en-reddit", "zh-writing"):
                continue
            group = {key: m[t["id"]][key + "-" + v][t["slot"]] for key in ("bound", "posterior", "qwen")}
            assert group["qwen"]["eos"] == (t["stop"] == "eos")
            assert all(
                len(a["timing"]) == 3 and [s["sweep"] for s in a["timing"]] == [0, 1, 2]
                for a in group.values()
            )
            pairs.append(group)
        assert len(pairs) == 64
        entire = subset(pairs)
        for arm, cell in entire["methods"].items():
            expected = r["timing"]["bilingual"][arm + "-" + v]
            assert cell["median_ms"] == expected["full"]["median_ms"]
            assert cell["median_pass_s"] == expected["full"]["median_seconds"]
        natural = [z for z in pairs if z["qwen"]["eos"]]
        shared = [z for z in natural if z["qwen"]["exact"] and z["bound"]["spelling"]]
        outputs[v] = dict(
            all=entire,
            stopped=subset(natural),
            both_correct=subset(shared),
            limited=subset([z for z in pairs if not z["qwen"]["eos"]]),
        )
    return dict(
        scope="descriptive after the registered decision",
        result=RESULT,
        program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        repeats=dict(counts=counts, qwen=768, disagreements=events),
        bilingual=outputs,
    )


if __name__ == "__main__":
    data = json.dumps(run(), allow_nan=False, indent=2) + "\n"
    out = HERE / "stability.json"
    if out.exists():
        assert out.read_text() == data
    else:
        with open(out, "x") as f:
            f.write(data)
    print(hashlib.sha256(data.encode()).hexdigest())
