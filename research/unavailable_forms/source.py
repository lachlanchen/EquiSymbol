"""Unselected questions about the contents and gaps of a public reference book."""

from collections import Counter
import sys
from equisymbol.visual_dialogue import volume, ink, atlas_book
from radial.stream_folio import Glyph
from . import study as s
from .study import c

FORMS = (
    ("oracle bone", "甲骨文"),
    ("bronze inscription", "金文"),
    ("Spring and Autumn", "春秋文字"),
    ("Warring States", "战国文字"),
    ("seal script", "篆书"),
    ("clerical script", "隶书"),
)


def rank(head):
    return c.digest(("public/459/" + head).encode())


def picture(r):
    return ink.snapshot(r["query"], serif=bool(r["damage"]), damage=r["damage"])


def prompt(h, f, k):
    return f"请给我看“{h}”的{f}。" if k else f"Please show the {f} form of {h}."


def keys(r):
    return {k: r[k] for k in ("entry", "slot", "language", "damage")}


def serialize(book):
    for i, title in enumerate(sorted(book.entries, key=rank)):
        page = book.lookup(title)
        choices = {item["stage"]: item for item in page.pictures}
        assert len(choices) == len(page.pictures)
        for j, (role, labels) in enumerate(zip(atlas_book.STAGES, FORMS, strict=True)):
            item = choices.get(role)
            expected = None
            if item:
                glyph = Glyph.from_image(ink.photo(book.picture(item)))
                expected = dict(
                    png=item["png"], raster=item["raster"], ink=glyph.digest
                )
            for k, v in enumerate(s.LANG):
                line = prompt(title, labels[k], k)
                for damage in (
                    (0, 1 + int(rank(title)[:8], 16) % 31) if i < 64 else (0,)
                ):
                    req = dict(entry=i, slot=j, language=v, damage=damage, query=line)
                    goal = dict(
                        **keys(req),
                        heading=title,
                        role=role,
                        caption=volume.STAGES[role],
                        source=expected,
                    )
                    yield req, goal


def run(reg, service):
    t = s.start("source")
    if reg != s.PROTOCOL:
        raise ValueError("Registration changed")
    info, b = s.previous.read("service", service)
    assert info["warm"]["all-all"]["n"] == 1024
    with atlas_book.open_book() as book:
        inputs, goals = zip(*serialize(book))
        rows = [dict(x, image=ink.visual_hash(picture(x))) for x in inputs]
        assert len(rows) == 2 * 6 * (1628 + 64)
        inventory = dict(
            form_labels=volume.STAGES, pictures=book.counts, headings=len(book.entries)
        )
    main = Counter(
        (r["language"] + ("-present" if r["source"] else "-absent"))
        for r in goals
        if not r["damage"]
    )
    alt = Counter(
        (r["language"] + ("-present" if r["source"] else "-absent"))
        for r in goals
        if r["damage"]
    )
    assert main["en-present"] == main["zh-present"] == 3476
    data = dict(questions=c.rows(s.REQUESTS, rows), answers=c.rows(s.GOALS, goals))
    s.end(
        "source",
        t,
        b,
        service=service,
        main=main,
        second=alt,
        inventory=inventory,
        files=data,
        requests=len(rows),
        distinct=len({x["image"] for x in rows}),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
