"""Source enrollment for a separate chronology comparison. No predictions."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import ink, volume as v
from research.script_history import choose as history, pages
from research.verified_heading import choose as point
from research.visual_anchor import choose as anchor
from research.visual_dialogue import common as c
from . import requests as q

E = c.BASE / "illustrated-order"
W = c.HOME / "illustrated-order"
R = Path("research/illustrated_order")
PROTOCOL = "8cda074ed4fe410ae81eec393edd6385ce0eb98641c08f04d176726f12d10507"
HEADINGS = "4cc3de233e327dac5208e28c5c4c69e3454aea64971e95df768561a7b1192b2b"
INSERTED = "d1b0d2c49214648667cc4689075ed8da6eec07f509c4eb2b9de502c9102e580f"
COMPARISON = "a7ee506ff8b23ddc087772d787f675276dff00e49adfbb9b27be000b16d649bd"
SEED = 1200378
EXAMPLES = "水火木金土天地人日月牛山"
OUT = E / "sources.json"
DATA = W / "sources"
LIMIT = 128
vl = history.old


def pins():
    bindings = {
        **point.pins(),
        **anchor.pins(),
        **history.pins(),
        **c.pins([R / "requests.py", R / "choose.py"]),
        str(history.E / "result.json"): COMPARISON,
        str(point.SOURCE): HEADINGS,
        str(anchor.SOURCES): INSERTED,
        str(E / "protocol.md"): PROTOCOL,
    }
    c.verify(bindings)
    return bindings


def blocked():
    heads, families, marks = point.previous.guide.exclusions()
    for row in (
        point.previous.guide.inputs(point.previous.PRIOR)
        + point.previous.fresh(point.types.PREVIOUS)
        + point.types.inputs(point.TYPES)
        + point.fresh(HEADINGS)
    ):
        heads.add(c.identity(row["title"]))
        families.add(row["family"])
        marks.update(row["rows"])
    atlas = point.atlas.forms.Atlas()
    report = anchor.verify(INSERTED)
    both = anchor.select(atlas)
    assert len(both) == report["subjects"]
    for name, rows in point.atlas.matches(atlas) + both:
        heads.add(c.identity(name))
        marks.update(x.ink.digest for x in rows.values())
    heads.update(map(c.identity, (*EXAMPLES, *point.atlas.RESERVED)))
    with v.library() as book:
        for name in {n for n, _ in both} | set(EXAMPLES) | set(point.atlas.RESERVED):
            entry = book.lookup(name)
            if entry is not None:
                families.add(entry.group)
                for pic in v.pictures(entry):
                    g = history.Glyph.from_image(ink.photo(book.picture(pic)))
                    marks.add(g.digest)
    return heads, families, marks


def case(entry, table, key):
    base = history.case(entry, table, key)
    if isinstance(base, str):
        return base
    item, reference = base
    for j, request in enumerate(item["questions"]):
        language = ("en", "zh")[j // 2]
        text = q.ask(entry.head, key, language, j % 2)
        if not all(ink.supported(text, face) for face in [True, False]):
            return "cannot print"
        request["text"] = text
        photo = vl.student_photo(request)
        request["question"] = ink.visual_hash(photo)
    assert len({r["question"] for r in item["questions"]}) == 4
    return item, reference


def build(pin):
    tick = c.start()
    if pin != PROTOCOL or OUT.exists() or DATA.exists():
        raise ValueError("Check reservation")
    files = pins()
    heads, families, marks = blocked()
    choices = [
        (q.rank("subject/" + k), k)
        for k, page in vl.scan(v.CATALOGUE)
        if v.han(page.head) and len(v.pictures(page)) >= 3
    ]
    eligibility = dict(
        heads=len(heads),
        families=len(families),
        pictures=len(marks),
        candidates=len(choices),
    )
    print(eligibility, flush=True)
    counts = Counter()
    rows = []
    targets = []
    with v.library() as book:
        for rank, key in sorted(choices):
            if len(rows) == LIMIT:
                break
            entry = book.lookup(key)
            if c.identity(entry.head) in heads or entry.group in families:
                counts["earlier or repeated"] += 1
                continue
            try:
                table, _ = v.table(book, entry)
                dos = {r.ink.digest for r in pages.slots(table)}
                if marks & dos:
                    counts["drawing overlap"] += 1
                    continue
                item = case(entry, table, rank)
            except ValueError as error:
                if not str(error).startswith(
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
                counts["unprintable"] += 1
                continue
            if isinstance(item, str):
                counts[item] += 1
                continue
            row, target = item
            row["ordinal"] = len(rows)
            rows.append(row)
            targets.append(target)
            heads.add(c.identity(entry.head))
            families.add(entry.group)
            marks.update(dos)
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "ledger"
        folder.mkdir()
        entries = {
            k: c.rows(folder / (k + ".jsonl.gz"), values)
            for k, values in (("inputs", rows), ("references", targets))
        }
        c.verify(files)
        folder.rename(DATA)
    record = dict(
        bindings=files,
        files=entries,
        eligible=len(rows) >= 64,
        selected=len(rows),
        prior=eligibility,
        stages=Counter(str(r["counts"]) for r in targets),
        excluded=counts,
        order=c.digest(c.orjson.dumps([i["rank"] for i in rows])),
        cost=c.cost(tick),
    )
    print(
        "sources",
        c.save(OUT, record),
        record["selected"],
        counts,
        record["stages"],
        flush=True,
    )


def inputs(pin):
    card = c.read(OUT, pin)
    if not card["eligible"] or card["bindings"] != pins():
        raise ValueError("Invalid cohort")
    rows = list(c.consume(DATA / "inputs.jsonl.gz", card["files"]["inputs"]))
    assert card["order"] == c.digest(c.orjson.dumps([r["rank"] for r in rows]))
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
