"""Independent first-difference classification for the two delivered lists."""

import gzip
import hashlib
import json
import pathlib
from collections import Counter
from research.visual_dialogue import common as c


def what(e, o):
    if o == e:
        return "same"
    if len(o) != len(e):
        return "count"
    if [x[:2] for x in e] != [x[:2] for x in o]:
        return "location"
    if [x[2] for x in e] != [x[2] for x in o]:
        return "cut"
    return "proposed"


def main():
    d = pathlib.Path("evidence/stream-v1/list-application")
    s = pathlib.Path(".local/stream-v1/list-application/checked.jsonl.gz")
    r = c.read(
        d / "result.json",
        "e742a9acc5f7bf0830d2fc7e70823c275374b5d89bb5002987f2486c47ab06e3",
    )
    assert hashlib.sha256(s.read_bytes()).hexdigest() == r["files"][s.name]
    with gzip.open(s) as f:
        rows = list(map(json.loads, f))
    assert len(rows) == 384
    totals = Counter()
    for view in ("clean", "jpeg", "typed"):
        stats = Counter()
        for a in rows:
            if a["view"] == view:
                for k in ["parts", "mode"]:
                    reason = what(a["earlier"][k], a["output"][k])
                    assert a["same"][k] == (reason == "same")
                    stats[reason] += 1
        print(
            view,
            sum(a["view"] == view and all(a["same"].values()) for a in rows),
            dict(stats),
        )
        totals.update(stats)
    print(dict(totals))
    typed = {r["ordinal"]: r for r in rows if r["view"] == "typed"}
    wh = Counter()
    picture = c.read(c.BASE / "answer-sets/pictures.json", r["material"])
    for j, x in enumerate(
        c.consume(
            c.HOME / "answer-sets/printed.jsonl.gz",
            picture["files"]["printed.jsonl.gz"],
        )
    ):
        if j not in typed:
            continue
        assert x["id"] == typed[j]["id"]
        changed = any(
            c.isspace() and c != " "
            for field in ["question", "passage"]
            for c in x[field]
        )
        wh[changed, all(typed[j]["same"].values())] += 1
    print(dict(wh))


if __name__ == "__main__":
    main()
