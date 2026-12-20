"""Independent shelf subjects for testing a question-side visual pointer."""

from collections import Counter
from pathlib import Path
import re
import sys

from research.illustrated_guide import choose as guide
from research.visual_library import choose as vl
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import volume as v, ink

E = c.BASE / "visual-focus"
W = c.HOME / "visual-focus"
R = Path("research/visual_focus")
SOURCE = E / "sources.json"
PLAN = "4f49dc35af365b42c49b8bd1a21a0eb913adc33919697fa19fb761f5747de02f"
SHELF = "44df9284c022d0b7103e01f211edeea7158814e2a422bff3f53cbc02fdb2e693"
PRIOR = "6ce1f7e44d878f8e985cc23334b2abb71a8eabb09a59391c3f596f646a882147"
MODEL = "be2f713ece4ee30f5c658329f46a92cca38a48164eada36742485404677d02ef"
SEED = 1200372


def pins():
    result = {
        **guide.pins(),
        str(guide.SOURCE): PRIOR,
        str(E / "protocol.md"): PLAN,
        str(vl.E / "fit.json"): MODEL,
        **c.pins([R / "choose.py"]),
    }
    c.verify(result)
    return result


def rank(text):
    return c.digest(("visual-focus/1200372/" + text).encode())


def candidates():
    pools = {k: [] for k in ("sign", *vl.KINDS)}
    alphabet = set()
    for j, (key, page) in enumerate(vl.scan(v.CATALOGUE)):
        if v.han(page.head):
            alphabet.add(page.head)
            if len(v.pictures(page)) >= 2 and any(
                k == "Mandarin" for k, _ in v.facts(page)
            ):
                pools["sign"].append((rank("sign/" + key), key))
        elif re.fullmatch("[A-Za-z*-]{1,26}", page.head) and re.search(
            "[A-Za-z]", page.head
        ):
            roles = {k for k, _ in v.facts(page)}
            if len(roles) >= 2:
                for kind, types in vl.KINDS.items():
                    if any(a in roles and b in roles for a, b in types):
                        pools[kind].append((rank(kind + "/" + key), key))
    assert j + 1 == 484756
    return sorted(alphabet), {
        k: sorted(rows, reverse=True) for k, rows in pools.items()
    }


def roster():
    heads, families, marks = guide.exclusions()
    for row in guide.inputs(PRIOR):
        heads.add(c.identity(row["title"]))
        families.add(row["family"])
        marks.update(row["rows"])
    alphabet, pools = candidates()
    print("all", len(alphabet), {k: len(y) for k, y in pools.items()}, flush=True)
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
        "alphabet": c.save(W / "names.json", alphabet),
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
