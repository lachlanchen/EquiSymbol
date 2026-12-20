"""Reserve authentic, unseen illustrated headwords. Keep target order separate."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from equisymbol.visual_dialogue import volume as v, ink
from radial.stream_folio import Glyph
from research.visual_dialogue import common as c, corpus
from research.visual_library import choose as old
from research.inline_glyphs import choose as mixed
from . import pages as p

E = c.BASE / "script-history"
W = c.HOME / "script-history"
R = Path("research/script_history")
PLAN = "3050ad0df92eb00b2092f71cd4a4a84e1e381548b485125c415d4f9cc4db1ce7"
LIB = "44df9284c022d0b7103e01f211edeea7158814e2a422bff3f53cbc02fdb2e693"
MIX = "c0f8baed0bce796e303ba294164cce32bacd0b84381031058ab9fa42bc2ed7bd"
SOURCE = E / "sources.json"
DATA = W / "sources"
N = 128
FILES = [
    R / "pages.py",
    R / "choose.py",
    *old.FILES,
    mixed.R / "choose.py",
    mixed.R / "requests.py",
]


def pins():
    files = {
        **old.checks(),
        **c.pins(FILES),
        str(E / "protocol.md"): PLAN,
        str(old.E / "requests.json"): LIB,
        str(mixed.E / "requests.json"): MIX,
    }
    c.verify(files)
    return files


def block():
    prior = corpus.training(old.GENERAL)
    heads = {t["head"] for t in prior if t.get("head")}
    families = {t["family"] for t in prior if t.get("family")}
    heads.update(map(c.identity, mixed.EXAMPLES))
    # Include the digests of every row on older pages. This does not
    # identify which rows the earlier held questions actually requested.
    marks = set()
    for pool in ("fit", "review"):
        for row in old.source(LIB, pool) + mixed.source(MIX, pool):
            heads.add(c.identity(row["title"]))
            families.add(row["family"])
            marks.update(row["rows"])
    return heads, families, marks


def photograph(table, key):
    image, boxes = table.render(labels=key != "blind")
    assert len(boxes) == len(table.rows)
    for box, r in zip(boxes, table.rows, strict=True):
        if Glyph.from_image(image.crop(box)) != r.ink:
            raise ArithmeticError("Original shape changed")
    return ink.visual_hash(image)


def case(page, table, key):
    seq = p.positions(table)
    if not 3 <= len(seq) < len(table.rows):
        return "set size"
    if any(
        len(row.addresses) != 1
        and any(ref["field"] in v.STAGES for ref in row.addresses)
        for row in table.rows
    ):
        return "fused stage"
    qs = []
    for lang in ("en", "zh"):
        for rev in (False, True):
            text = p.ask(page.head, key, lang, rev, True)
            if not all(ink.supported(text, serif) for serif in (False, True)):
                return "question face"
            q = dict(
                text=text, serif=True, damage=1 + p.pick(f"photo/{len(qs)}/{key}", 31)
            )
            q["question"] = ink.visual_hash(old.student_photo(q))
            qs.append(q)
    if len({q["question"] for q in qs}) != 4:
        raise ArithmeticError("Two identical questions")
    images = {}
    refs = {}
    for name, u in p.views(table, key).items():
        images[name] = photograph(u, name)
        refs[name] = [u.rows[i - 1].ink.digest for i in p.positions(u)]
    assert len(set(images.values())) == 5
    record = dict(
        title=page.head,
        rank=key,
        family=page.group,
        questions=qs,
        images=images,
        rows=[r.ink.digest for r in table.rows],
    )
    answer = dict(
        rank=key,
        counts=len(seq),
        sources=[table.rows[i - 1].addresses[0] for i in seq],
        originals=refs,
    )
    return record, answer


def collect():
    heads, families, marks = block()
    old_counts = [len(s) for s in (heads, families, marks)]
    choices = []
    for k, page in old.scan(v.CATALOGUE):
        if v.han(page.head) and len(v.pictures(page)) >= 3:
            choices.append((p.rank(k), k))
    print("inventory", len(choices), old_counts, flush=True)
    counts = Counter()
    review, refs = [], []
    with v.library() as book:
        for key, k in sorted(choices):
            if len(review) == N:
                break
            page = book.lookup(k)
            if c.identity(page.head) in heads:
                counts["previous example"] += 1
                continue
            if page.group in families:
                counts["previous family"] += 1
                continue
            try:
                table, _ = v.table(book, page)
                if {r.ink.digest for r in p.slots(table)} & marks:
                    counts["prior matched pixels"] += 1
                    continue
                out = case(page, table, key)
            except ValueError as ex:
                if not str(ex).startswith(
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
                counts["cannot print"] += 1
                continue
            if isinstance(out, str):
                counts[out] += 1
                continue
            item, ans = out
            item["ordinal"] = len(review)
            review.append(item)
            refs.append(ans)
            families.add(page.group)
            heads.add(c.identity(page.head))
            marks.update(ans["originals"]["clear"])
    assert len({a["family"] for a in review}) == len(review)
    assert len({r["question"] for a in review for r in a["questions"]}) == 4 * len(
        review
    )
    return (
        review,
        refs,
        dict(
            initial=old_counts,
            raw=len(choices),
            unvisited=len(choices) - len(review) - sum(counts.values()),
            excluded=counts,
            length=Counter(str(a["counts"]) for a in refs),
            labels=Counter(x["field"] for a in refs for x in a["sources"]),
            families=len(review),
            order=c.digest(c.orjson.dumps([a["rank"] for a in review])),
        ),
    )


def build(plan):
    clock = c.start()
    if plan != PLAN or DATA.exists() or SOURCE.exists():
        raise ValueError("Missing registration or existing data")
    files = pins()
    review, refs, stats = collect()
    W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=W) as tmp:
        tmp = Path(tmp) / "case"
        tmp.mkdir()
        ledger = {
            k: c.rows(tmp / (k + ".jsonl.gz"), items)
            for k, items in (("inputs", review), ("references", refs))
        }
        c.verify(files)
        tmp.rename(DATA)
    body = dict(
        bindings=files,
        stats=stats,
        files=ledger,
        qualified=len(review) >= 64,
        cost=c.cost(clock),
    )
    print("sealed", c.save(SOURCE, body), stats, body["cost"], flush=True)


def inputs(pin):
    body = c.read(SOURCE, pin)
    if body["bindings"] != pins():
        raise ValueError("Changed projection")
    rows = list(c.consume(DATA / "inputs.jsonl.gz", body["files"]["inputs"]))
    assert c.digest(c.orjson.dumps([a["rank"] for a in rows])) == body["stats"]["order"]
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
