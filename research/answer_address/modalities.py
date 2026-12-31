"""Which of the same questions work through both visual input routes?

Read only a verified ledger. Never modify the pooled decision or choose a reader
using this description of the photographed DROP subset.
"""

from __future__ import annotations

from collections import Counter
import sys

from . import study as s

READERS = ("old", "page", "address")


def clean(r):
    return not r["exposed"]["page"] and not r["exposed"]["question"]


def is_number(r):
    return r["positive"] and r["novel"]


def paired(left, right, k):
    groups = Counter()
    counts = Counter()
    for i, r in left.items():
        q = right[i]
        for v in ("group", "kind", "novel", "exposed", "positive"):
            assert q[v] == r[v]
        a, b = r[k], q[k]
        assert a["em"] in (0, 1) and b["em"] in (0, 1)
        pattern = ("neither", "image", "type", "both")[2 * int(a["em"]) + int(b["em"])]
        counts[pattern] += 1
        groups[r["group"]] += 1
    return dict(
        n=len(left),
        groups=len(groups),
        **{key: counts[key] for key in ("neither", "image", "type", "both")},
    )


def by_question(ledger):
    keyed = {}
    for row in ledger:
        if row["view"] == "moved":
            continue
        k = row["view"] if row["view"] == "typed" else row["corpus"]
        group = keyed.setdefault(k, {})
        assert row["id"] not in group
        group[row["id"]] = row
    typed = keyed["typed"]
    pics = keyed["drop"]
    sub = {i: typed[i] for i in pics}
    tests = {
        "all": sub,
        "no_string": {i: r for i, r in sub.items() if clean(r)},
        "number": {i: r for i, r in sub.items() if is_number(r)},
    }
    diagonal = {
        label: {k: paired(rows, pics, k) for k in READERS}
        for label, rows in tests.items()
    }
    novel = {}
    for name, rows in keyed.items():
        fresh = [r for r in rows.values() if clean(r)]
        novel[name] = dict(
            n=len(fresh),
            groups=len({r["group"] for r in fresh}),
            hits={k: sum(r[k]["em"] for r in fresh) for k in READERS},
        )
    return diagonal, novel


def main(pin):
    t, b = s.begin(
        "modalities", s.R / "modalities.py", s.path("result"), s.path("verification")
    )
    valid = s.read("verification", pin)
    assert valid["verified"] and valid["records"] == 11310
    primary = s.read("result", valid["result"])
    data = list(s.rows(primary, "outcomes.gz"))
    assert len(data) == valid["records"]
    pairs, unseen = by_question(data)
    for k, item in pairs["all"].items():
        assert (
            item["n"] == 383
            and item["image"] + item["both"]
            == primary["scores"]["drop"]["pictured"]["score"][k]["hits"]
        )
        assert (
            item["type"] + item["both"]
            <= primary["scores"]["typed"]["scores"]["score"][k]["hits"]
        )
    s.finish(
        "modalities",
        t,
        b,
        verification=pin,
        result=valid["result"],
        verified=True,
        paired=pairs,
        neither_string_seen=unseen,
        selected=valid["choice"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
