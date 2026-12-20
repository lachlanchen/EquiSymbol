"""Audit paired credits, costs and the distinction between titles and readings."""

from collections import defaultdict, Counter
import sys
import unicodedata
import numpy as np
from .choose import c, E, W, R


def same(x):
    return unicodedata.normalize("NFKC", x).casefold().split()


def verify(pin):
    clock = c.start()
    dest = E / "recount.json"
    if dest.exists():
        raise FileExistsError(dest)
    result = c.read(E / "result.json", pin)
    answers = c.read(E / "free.json", result["freeze"])
    entries = c.read(E / "sources.json", answers["source"])
    known = list(c.consume(W / "grades.jsonl.gz", result["ledger"]))
    gold = {
        e["rank"]: e["answers"]
        for e in c.consume(
            W / "panel/references.jsonl.gz", entries["files"]["references"]
        )
    }
    original = c.consume(W / "free/log.jsonl.gz", answers["files"]["log.jsonl.gz"])
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    details = defaultdict(Counter)
    counts = Counter()
    issued = 0
    for rec, raw in zip(known, original, strict=True):
        assert all(rec[k] == raw[k] for k in ["view", "rank", "index"])
        expected = gold[rec["rank"]][rec["index"]]["text"]
        group = rec["pool"] + "-" + rec["view"]
        counts["located"] += rec["right_page"]
        for mode, turn in raw["turns"].items():
            value = turn["answer"]["record"] if turn else {}
            issued += int(turn is not None and not turn["reuse"])
            complete = (
                value.get("stop") in ("stop", "close") and value.get("text") is not None
            )
            hit = complete and same(value["text"]) == same(expected)
            allow = mode != "opened" or rec["right_page"]
            expected_hit = hit and allow
            assert rec["scores"][mode]["correct"] == expected_hit
            assert rec["scores"][mode]["spelling"] == hit
            counts[mode] += expected_hit
            grouped[group][mode][rec["family"]].append(expected_hit)
            if mode == "opened":
                err = (
                    "entry"
                    if not allow
                    else "incomplete"
                    if not complete
                    else "wording"
                    if not hit
                    else "correct"
                )
                details[rec["kind"]][err] += 1
    assert len(known) == 512 and len(gold) == 128
    gen = np.random.default_rng(1200381)
    both = Counter()
    for k in ("sign-typed", "sign-picture", "word-typed", "word-picture"):
        answers_by_group = grouped[k]
        profiles = {
            name: np.array([int(all(items)) for items in values.values()])
            for name, values in answers_by_group.items()
        }
        for name, array in profiles.items():
            assert (
                len(array) == 64
                and sum(array) == result["groups"][k]["counts"][name]["both"]
            )
            both[name] += int(sum(array))
        replicates = gen.integers(0, 64, size=(10000, 64))
        for key, m in result["groups"][k]["pairs"].items():
            left, right = key.split("-")
            d = profiles[left] - profiles[right]
            counts_per_row = np.array(
                [np.bincount(row, minlength=64) for row in replicates]
            )
            replicates_d = counts_per_row @ d / 64
            assert m["interval"] == np.percentile(replicates_d, [2.5, 97.5]).tolist()
            assert int(sum(d > 0)) == m["gains"] and int(sum(d < 0)) == m["losses"]
    assert result["passed"] and all(
        g["checks"]["half"] for g in result["groups"].values()
    )
    print(counts, both, issued, details, flush=True)
    binds = {str(E / "result.json"): pin, **c.pins([R / "recount.py"])}
    print(
        c.save(
            dest,
            dict(
                bindings=binds,
                individual=counts,
                paired=both,
                issued=issued,
                observations=4 * len(known),
                failure_by_kind=details,
                cost=c.cost(clock),
            ),
        )
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
