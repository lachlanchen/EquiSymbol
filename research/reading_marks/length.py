"""Post hoc ceiling for the unchanged short replies, preserving every long request."""

from collections import Counter
import json

from . import study as s


def recount(doc):
    rows = list(s.rows(doc, "grades.gz"))
    assert len(rows) == 338 and all(r["ordinal"] == i for i, r in enumerate(rows))
    cases = [r for r in rows if all(t == "answered" for t in r["status"])]
    only = {
        k: sum(all(t[k][0] for t in r["hits"]) for r in cases)
        for k in ("mixed", "change")
    }
    status = {}
    for a, idx in (("words", (1, 2)), ("drawing", (0, 3))):
        t = Counter(r["status"][i] for r in rows for i in idx)
        assert sum(t.values()) == 676 and set(t) == {"answered", "overlength"}
        short = sum(
            r["hits"][i]["mixed"][0]
            for r in rows
            for i in idx
            if r["status"][i] == "answered"
        )
        assert short == doc["sections"]["all"]["arms"]["mixed"][a]
        status[a] = dict(**t, hits=short, ceiling=short + t["overlength"])
    return dict(all_fit=len(cases), hits=only, limits=status)


if __name__ == "__main__":
    print(
        json.dumps(
            recount(
                s.read(
                    "grade",
                    "a3deed3ba747dd19974edc6b0f46f5333b4d6c1eaf32c30498bab03ecdda3af9",
                )
            ),
            sort_keys=True,
        )
    )
