"""Post-score explanation of nonzero exchanged-label readings. No inference or model selection."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import gzip
import sys
import time
import orjson
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, read, sha

PUB = Path("evidence/stream-v1/handwriting/recognition/")
HOME = Path(".local/stream-v1/handwriting/recognition/")
OUT = PUB / "neighbours.json"


def rows(path, pin):
    if not pin or sha(path) != pin:
        raise ValueError("incorrect ledger")
    with gzip.open(path, "rb") as f:
        for raw in f:
            yield orjson.loads(raw)


def summarize(r, variant, cols):
    labels = [r[i]["label"] for i in variant]
    return dict(
        n=len(variant),
        distinct=len(set(labels)),
        hits={
            m: dict(
                hit=sum(r[i]["values"][m]["hit"] for i in variant),
                donated=sum(r[i]["values"][m]["exchange"] for i in variant),
                accepted=sum(r[i]["values"][m]["accepted"] for i in variant),
                correct=sum(r[i]["values"][m]["correct"] for i in variant),
            )
            for m in cols
        },
    )


def counts(pin):
    t = time.perf_counter()
    root = cpu()
    assert __debug__ and not OUT.exists() and sha(PUB / "verification.json") == pin
    check = read(PUB / "verification.json")
    assert check["total"] == 533764 and check["result"] == sha(PUB / "result.json")
    spec = read(PUB / "result.json")
    ledger = list(rows(HOME / "judgments.jsonl.gz", spec["ledger"]))
    assert len(ledger) == 76252
    controls = tuple(ledger[0]["values"])
    data = {}
    for name in spec["sets"]:
        use = [i for i, q in enumerate(ledger) if q["corpus"] == name and q["clean"]]
        same = []
        other = []
        for i in use:
            r = ledger[i]
            v = ledger[r["donor"]]
            assert r["i"] == i and v["corpus"] == name
            if r["label"] == v["label"]:
                assert all(r["values"][k]["exchange"] == v["values"][k]["hit"] for k in controls)
                same.append(i)
            else:
                other.append(i)
        z = summarize(ledger, same, controls)
        y = summarize(ledger, other, controls)
        assert z["n"] + y["n"] == spec["sets"][name]["clean"]["n"]
        for k in controls:
            a, b = z["hits"][k], y["hits"][k]
            base = spec["sets"][name]["clean"]["models"][k]
            assert a["donated"] + b["donated"] == base["exchange"]
            assert a["hit"] + b["hit"] == base["hit"]

        # No new exchange. Average exact status per observed label and per identifier.
        def macro(by):
            sizes = Counter(ledger[i][by] for i in use)
            return {
                m: sum(ledger[i]["values"][m]["hit"] / sizes[ledger[i][by]] for i in use) / len(sizes)
                for m in controls
            }

        data[name] = dict(
            same_label=z,
            different_label=y,
            same_writer=sum(ledger[i]["writer"] == ledger[ledger[i]["donor"]]["writer"] for i in use),
            clean_donor=sum(ledger[ledger[i]["donor"]]["clean"] for i in use),
            macro_by_label=macro("label"),
            macro_by_group=macro("writer"),
        )
        print(name, z["n"], y["n"], y["hits"]["faces"], flush=True)
    write(OUT, dict(recount=pin, program=sha(__file__), sets=data, cost=receipt(root, t)))
    print("sealed", sha(OUT))


if __name__ == "__main__":
    counts(*sys.argv[1:])
