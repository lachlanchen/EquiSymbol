"""Select a new roster after the ungated visual reader and before scoring."""

from collections import Counter
from pathlib import Path
import sys
from research.visual_dialogue import common as c
from research.visual_focus import choose as previous
from research.visual_typesetting import choose as types
from research.open_inscription import choose as atlas
from research.visual_library import choose as vl
from equisymbol.visual_dialogue import ink, volume as v

R = Path("research/verified_heading")
E = c.BASE / "verified-heading"
W = c.HOME / "verified-heading"
PLAN = "cb983713a0244dec4f99d0f44f2754cf2b5ec326c519b0f69495c839cc8134aa"
POINT = "452f8bfe4a4b8a1c7885c3be0cbf8b1c2cdc7d8b963f1a90309c90d643c30166"
TYPES = "feed292f5b5e46d7ca7e18741ccfad8aacecd0a17f32cd2b65c0fc7c0a937981"
PHOTO = "d30faf945ec917bafe97f722514c7bf314a8b45695988af8efe5d448367c8dd7"
SOURCE = E / "sources.json"
SEED = 1200375


def pins():
    files = {
        **types.pins(),
        **atlas.pins(),
        str(previous.E / "fit.json"): POINT,
        str(E / "protocol.md"): PLAN,
        str(types.SOURCE): TYPES,
        str(atlas.SOURCES): PHOTO,
        **c.pins([R / "choose.py"]),
    }
    c.verify(files)
    return files


def rank(s):
    return c.digest(("verified-heading/1200375/" + s).encode())


def roster():
    heads, families, marks = previous.guide.exclusions()
    for row in (
        previous.guide.inputs(previous.PRIOR)
        + previous.fresh(types.PREVIOUS)
        + types.inputs(TYPES)
    ):
        families.add(row["family"])
        heads.add(c.identity(row["title"]))
        marks.update(row["rows"])
    src = atlas.verify(PHOTO)
    catalogue = atlas.forms.Atlas()
    reservations = atlas.matches(catalogue)
    assert len(reservations) == src["subjects"]
    for name, rows in reservations:
        heads.add(c.identity(name))
        marks.update(s.ink.digest for s in rows.values())
    heads.update(map(c.identity, atlas.RESERVED))
    alphabet, older = previous.candidates()
    pools = {
        k: sorted([(rank(k + "/" + n), n) for _, n in values], reverse=True)
        for k, values in older.items()
    }
    rows = []
    stats = {}
    with v.library() as book:
        for pool, n in vl.LENGTHS["review"].items():
            kinds = ("sign",) if pool == "sign" else tuple(vl.KINDS)
            count = Counter()
            actual = 0
            while actual < n and any(pools[k] for k in kinds):
                for k in kinds:
                    while actual < n and pools[k]:
                        rk, key = pools[k].pop()
                        page = book.lookup(key)
                        if c.identity(page.head) in heads or page.group in families:
                            count["earlier"] += 1
                            continue
                        if not ink.supported(page.head) or "<|" in page.head:
                            count["no print"] += 1
                            continue
                        try:
                            item = vl.project(book, page, pool, k, rk, True, count)
                        except ValueError as err:
                            if not str(err).startswith(
                                (
                                    "No ink",
                                    "No visible glyph",
                                    "Use more compact",
                                    "A page has one",
                                    "Cluster beginning",
                                    "Use a shorter glyph",
                                )
                            ):
                                raise
                            count["render"] += 1
                            continue
                        if item is None:
                            continue
                        if marks.intersection(item["drawings"]):
                            count["previous drawing"] += 1
                            continue
                        item["ordinal"] = len(rows)
                        rows.append(item)
                        heads.add(c.identity(page.head))
                        families.add(page.group)
                        marks.update(item["drawings"])
                        actual += 1
                        break
            stats[pool] = dict(accepted=actual, excluded=count)
    return alphabet, rows, stats


def build(pin):
    start = c.start()
    if pin != PLAN:
        raise ValueError("preselection registration")
    files = pins()
    alphabet, rows, stats = roster()
    assert len(set(row["family"] for row in rows)) == len(rows)
    order = c.digest(c.orjson.dumps([row["rank"] for row in rows]))
    proofs = {
        "questions": c.rows(W / "questions.jsonl.gz", map(vl.pack, rows)),
        "references": c.rows(W / "references.jsonl.gz", rows),
    }
    data = dict(
        bindings=files,
        order=order,
        stats=stats,
        qualified=all(x["accepted"] >= 64 for x in stats.values()),
        files=proofs,
        alphabet=len(alphabet),
        families=len(rows),
        questions=sum(len(row["questions"]) for row in rows),
        stage_rectangles=sum(len(row["drawings"]) for row in rows),
        sources=Counter(s for row in rows for s in row["sources"]),
        cost=c.cost(start),
    )
    print("sealed", c.save(SOURCE, data), stats, len(rows), data["cost"])


def verify(pin):
    info = c.read(SOURCE, pin)
    if info["bindings"] != pins() or not info["qualified"]:
        raise ValueError("source integrity")
    return info


def fresh(pin):
    info = verify(pin)
    rows = list(c.consume(W / "questions.jsonl.gz", info["files"]["questions"]))
    assert c.digest(c.orjson.dumps([r["rank"] for r in rows])) == info["order"]
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
