"""Audit the parallel per-address records without reading any passage text."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import statistics

DIR = Path("evidence/stream-v1/page-encoder/glance/offline")
PINS = {
    "f32": "f0f302451ad4ca5a8c329b9311c2368da3e78d5dc5cc72393a9492843cc262a4",
    "f16": "f53b7b9946703f2fb8a47ee99081de49cf23653555d1c0940d06e6b2a4bc1c10",
    "i8": "50379d5610ce114a7822b1a1820864d005fd81b80ca6cc69294ada81310cd903",
}


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    record = dict(code=sha(Path(__file__)), inputs=PINS, formats={})
    base = None
    for key, pin in PINS.items():
        prefix = DIR / key
        path = prefix.with_suffix(".json")
        ledger = prefix.with_suffix(".jsonl.gz")
        assert sha(path) == pin
        x = json.loads(path.read_bytes())
        assert sha(ledger) == x["ledger"]
        with gzip.open(ledger, "rt") as f:
            rows = [json.loads(s) for s in f]
        if base is None:
            assert sha(Path("docs/reader.html")) == x["model"]["file_sha256"]
            base = rows
        for a, b in zip(base, rows, strict=True):
            for field in (
                "section",
                "index",
                "cells",
                "distinct",
                "candidates",
                "gap_lower",
                "old_exact",
            ):
                assert a[field] == b[field]
            assert b["certified"] == (b["gap_lower"] is None or b["gap_lower"] > b["spread_upper"])
            assert b["rgba"] == (a["picture"] == b["picture"])
            assert (
                b["address"] == (a["selected"] == b["selected"]) == (a["coordinate"] == b["coordinate"])
            )
            if b["certified"]:
                assert b["address"]
        sets = {k: [r for r in rows if r["section"] == k] for k in x["sections"]}
        assert sum(map(len, sets.values())) == len(rows) == 5631
        sets["all"] = rows
        for k, cases in sets.items():
            target = x["sections"].get(k, x["all_inputs"])
            assert len(cases) == target["n"] and sum(r["candidates"] for r in cases) == target["logits"]
            assert sum(r["address"] for r in cases) == target["same_address"]
            assert sum(r["rgba"] for r in cases) == target["same_rgba"]
            assert sum(r["certified"] for r in cases) == target["certified"]
            assert sum(r["cpu_exact"] for r in cases) == target["correct"]
            assert sum(r["old_exact"] for r in cases) == target["previous_correct"]
            assert (
                Counter(str(r["old_exact"]) + "/" + str(r["cpu_exact"]) for r in cases)
                == target["exact_changes"]
            )
            assert (
                abs(statistics.median(1000 * r["network"] for r in cases) - target["median_ms"]) < 1e-9
            )
        record["formats"][key] = dict(
            changed=sum(not r["address"] for r in rows),
            known_equal=sum(r["certified"] for r in rows),
            winner_changed_without_grade_change=sum(
                not r["address"] and r["old_exact"] == r["cpu_exact"] for r in rows
            ),
        )
    text = json.dumps(record, ensure_ascii=True, indent=2) + "\n"
    dest = DIR / "recount.json"
    if dest.exists():
        assert dest.read_text() == text
    else:
        with dest.open("x") as f:
            f.write(text)
    print(sha(dest), record["formats"])


if __name__ == "__main__":
    main()
