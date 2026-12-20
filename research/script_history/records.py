"""Authenticate the returned physical streams without opening the targets."""

from collections import Counter
from zipfile import ZipFile
from equisymbol.visual_dialogue import volume as v, library, columns
from research.visual_dialogue import common as c, responses
from research.visual_library import ledger as prev
from . import pages as p, choose as d

ARMS = ("original", "whole", "remove")
FILES = prev.FILES
VIEWS = ("actual", *p.VIEWS)
HOME = d.W / "replies"
SEAL = d.E / "freeze.json"


def locations(arm):
    if arm not in ARMS:
        raise ValueError("Invalid reader")
    return d.E / "replies" / (arm + ".json"), HOME / arm


def identity(row):
    return {k: row[k] for k in ("rank", "ordinal", "family", "title")}


def supplied(book, r):
    if "pool" in r:
        return {}
    page = book.lookup(r["title"])
    table, _ = v.table(book, page)
    if page.group != r["family"] or [x.ink.digest for x in table.rows] != r["rows"]:
        raise ValueError("Reference page has changed")
    options = p.views(table, r["rank"])
    if {k: d.photograph(t, k) for k, t in options.items()} != r["images"]:
        raise ValueError("Control print changed")
    return options


def read(arm, pin, files, source):
    card, root = locations(arm)
    meta = c.read(card, pin)
    if (
        meta["bindings"] != files
        or meta["arm"] != arm
        or set(meta["files"]) != set(FILES)
    ):
        raise ValueError("Changed writer or reader")
    paths = [root / k for k in FILES]
    for k, path in zip(FILES, paths, strict=True):
        c.check(path, meta["files"][k])

    def rows(i):
        return c.consume(paths[i], meta["files"][FILES[i]])

    items = list(rows(0))
    keys = set()
    counts = Counter()
    with v.library() as book, ZipFile(paths[1]) as z:
        for r, item, t in zip(source, items, rows(2), strict=True):
            if identity(r) != item["source"] or t["rank"] != r["rank"]:
                raise ValueError("Incorrect row address")
            alternatives = supplied(book, r)
            assert set(alternatives) == (set() if "pool" in r else set(p.VIEWS))
            for q, turn in zip(r["questions"], item["turns"], strict=True):
                prev.picture(q)
                if (
                    q["question"] != turn["question"]
                    or turn["title"]["limit"] != columns.MAX_TITLE
                ):
                    raise ValueError("Wrong question or budget")
                h = responses.replay(z, turn["title"], keys)
                page, status = library.read_page(book, h)
                options = {"actual": page, **alternatives}
                assert (
                    status == turn["status"] and options.keys() == turn["views"].keys()
                )
                for view, table in options.items():
                    ans = turn["views"][view]
                    if table is None:
                        assert ans is None and view == "actual"
                        continue
                    assert prev.summary(table, view == "blind") == ans["input"]
                    prev.replay(z, keys, ans["answer"], table)
                    counts[view] += 1
                counts["earlier" if "pool" in r else "new"] += 1
        assert {k + ".eqg" for k in keys} == set(z.namelist()) and len(
            z.namelist()
        ) == len(keys) == meta["packets"]
    assert (
        counts == meta["counts"]
        and counts["earlier"] == 896
        and counts["new"] == 4 * (len(source) - 224)
    )
    return items
