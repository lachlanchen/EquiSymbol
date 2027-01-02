"""Post hoc. Count unchanged readings whose neighbours changed the padded width."""

from collections import Counter
import sys
from . import study as s
from .study import c


def report(rows, ledger, plan):
    counters = {}
    widths = Counter()
    for group in plan:
        w, r = (
            max(rows[arm][i]["lengths"]["ask"] for i in group)
            for arm in ("original", "input")
        )
        widths["same" if w == r else "different"] += 1
        for i in group:
            left, right = (rows[k][i] for k in ("original", "input"))
            assert (left["view"], left["key"], left["packet"]) == (
                right["view"],
                right["key"],
                right["packet"],
            )
            a, d = left["answers"]["ask"], right["answers"]["ask"]
            name = left["key"], left["view"]
            old, new = (ledger[name, k] for k in ("original", "input"))
            score = ledger[name, "both"]
            label = old["lang"] + "-" + old["view"]
            # The source replay established that no old known mark changed.
            # If the count did not decrease, normalized input IDs agree exactly.
            if left["blocked"] == right["blocked"]:
                assert left["lengths"] == right["lengths"]
                bucket = "same" if w == r else "padding"
            else:
                assert left["blocked"] > right["blocked"]
                bucket = "replacement"
            m = counters.setdefault(label, {}).setdefault(bucket, Counter())
            m.update(
                n=1,
                changed=new["changed"],
                changed_both=score["changed"],
                tokens=int(a["trace"] != d["trace"]),
                original=old["whole"],
                input=new["whole"],
                both=score["whole"],
                input_gain=int(new["whole"] > old["whole"]),
                input_loss=int(new["whole"] < old["whole"]),
                gain=int(score["whole"] > old["whole"]),
                loss=int(score["whole"] < old["whole"]),
            )
    return counters, widths


def main(pin):
    from research.written_numbers.emit import batches

    t, b = s.begin(
        "padding",
        s.R / "padding.py",
        "research/written_numbers/emit.py",
        s.R / "emit.py",
        c.check(s.path("check"), pin),
    )
    audit = s.read("check", pin)
    grade = s.read("grade", audit["grade"])
    d = s.read("emit", grade["emit"])
    truth = {
        ((x["key"], x["view"]), x["arm"]): x for x in s.rows(grade, "judgments.gz")
    }
    rows = {"original": [], "input": []}
    for item in s.rows(d, "observations.gz"):
        if item["model"] in rows:
            rows[item["model"]].append(item)
    lengths = {i: y["lengths"]["ask"] for i, y in enumerate(rows["original"])}
    assert len(lengths) == 1536 and len(truth) == 6144
    plan = list(batches(lengths))
    assert len(plan) == d["groups"]
    counters, widths = report(rows, truth, plan)
    assert sum(x["n"] for a in counters.values() for x in a.values()) == 1536
    s.finish("padding", t, b, check=pin, posthoc=True, counts=counters, widths=widths)


if __name__ == "__main__":
    main(*sys.argv[1:])
