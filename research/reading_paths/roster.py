"""No model imports or rankings. Commit source addresses before authoring questions."""

from collections import defaultdict, Counter
import sqlite3
import json
import re
from . import study as p
from .study import b, ed, c

HISTORY = c.BASE / "book-history/pages.json"
HISTORY_PIN = "5b1ffd0544804acf872a98b0626029607f0839b9dedd3723105f2801405b87f5"
HEAD = "new-heads.gz"
INCIDENT = "source-review.json"
STAGE = "roster"


def database(key):
    return ed.PRIVATE / (key + ".sqlite3")


def inventory(k, unavailable, excluded):
    places = defaultdict(set)
    with sqlite3.connect(
        "file:" + str(database(k)) + "?mode=ro&immutable=1", uri=True
    ) as db:
        for head, raw in db.execute("SELECT head,locator FROM text WHERE kind='entry'"):
            if head and re.fullmatch("[a-zA-Z]{5,16}", head):
                places[head.lower()].update(json.loads(raw)["pages"])

    def order(word):
        return c.digest(f"VisualRun1/{k}/{word}")

    targets = sorted(
        (w, next(iter(ns)))
        for w, ns in places.items()
        if len(ns) == 1 and w not in unavailable and not ns & excluded
    )
    used = set()
    stock = []
    for word, page in sorted(targets, key=lambda item: order(item[0])):
        if page in used:
            continue
        stock.append(dict(edition=k, page=page, head=word, order=order(word)))
        used.add(page)
    return stock[:96], len(targets), len(stock)


def main():
    tick, pins = p.begin(
        STAGE, p.R / "roster.py", b.path("editions"), b.path("questions"), HISTORY
    )
    earlier = c.read(HISTORY, HISTORY_PIN)
    old = b.read("editions", p.VOLUMES)
    assert b.read("questions", p.QUESTIONS)["editions"] == p.VOLUMES
    excluded = defaultdict(set)
    for k, d in old["books"].items():
        excluded[k].update(d["sample"])
    unavailable = set()
    for r in b.rows(old, ed.HEADINGS):
        excluded[r["edition"]].add(r["page"])
        unavailable.add(r["head"])
    openings = defaultdict(set)
    for r in earlier["cases"]:
        openings[r["book"]].add(r["page"])
    headers = []
    records = {}
    for k in ed.ENGLISH[:3]:
        got, avail, unique = inventory(k, unavailable, excluded[k])
        assert len(got) >= 64
        for r in got:
            assert (
                r["page"] not in excluded[k]
                and r["head"] not in unavailable
                and 1 <= r["page"] <= old["books"][k]["pages"]
            )
            excluded[k].add(r["page"])
            unavailable.add(r["head"])
        headers.extend(got)
        records[k] = dict(
            proposals=avail,
            pages=unique,
            selected=len(got),
            database=c.sha(database(k)),
            first=got[0]["page"],
        )
    locations = []
    for k in p.ALL:
        n = old["books"][k]["pages"]
        avoid = excluded[k] | openings[k]
        candidates = [
            j for j in range(1, n + 1) if n <= j * 10 <= 9 * n and j not in avoid
        ]
        ordered = sorted(candidates, key=lambda i: c.digest(f"VisualQuestion1/{k}/{i}"))
        assert len(ordered) >= 8
        for j in ordered[:8]:
            locations.append(dict(edition=k, page=j, ordinal=len(locations)))
    files = {
        HEAD: c.rows(p.W / HEAD, headers),
        INCIDENT: c.save(p.W / INCIDENT, locations),
    }
    assert Counter(k["edition"] for k in locations) == {k: 8 for k in ed.ALL}
    p.publish(
        STAGE,
        tick,
        pins,
        n=len(headers),
        headers=records,
        locations=locations,
        files=files,
    )


if __name__ == "__main__":
    main()
