"""Continue an unbroken article order. Only new source pages are stored twice if visually distinct."""

from collections import Counter
from zipfile import ZipFile

from radial.stream_folio import png
from research.glyph_measure import reserve as gm
from research.press_test import typeset, cmrc

from . import study as s
from .study import c, g


def shifted(area):
    return [[x + s.LEFT, y + s.TOP, a + s.LEFT, b + s.TOP] for x, y, a, b in area]


def main():
    with cmrc.edition() as front:
        t, b = s.begin(
            "reservation",
            s.R / "reserve.py",
            g.R / "reserve.py",
            front.R / "reserve.py",
            front.R / "typeset.py",
            front.R / "cmrc.py",
            c.check(gm.FACE, gm.PIN),
            *(c.check(path, k) for path, k in front.CHECKS.items()),
        )
        old, items = g.sources(s.RESERVE)
        assert len(items) == 2 * g.N
        old_images = g.asset(old, g.IMAGES)
        assert front.LIMIT == g.N
        try:
            front.LIMIT = 3 * g.N
            found, counts, manifest = cmrc.enroll()
        finally:
            front.LIMIT = g.N
        stats = Counter()
        entries = []
        gold = []
        seen = set()

        def write(f):
            with ZipFile(f, "w") as z, ZipFile(old_images) as archive:
                for i, (article, page, pair) in enumerate(found):
                    paper = page["context"]
                    if i < len(items):
                        prev = items[i]
                        assert prev["id"] == page["id"]
                        media = dict(prev["media"])
                        assert set(media) == set(g.FORMS)
                        photo = front.take(archive, media["jpeg"])
                    else:
                        serif, layout = typeset.image(paper)
                        photo, scaled = typeset.smaller(serif, layout)
                        _, grid, area = typeset.grid(paper)
                        book, justified = gm.proof(paper, stats)
                        media = {
                            k: front.add(z, seen, data)
                            for k, data in dict(
                                grid=png(grid), serif=png(serif), jpeg=photo, book=book
                            ).items()
                        }
                        gold.append(
                            dict(
                                i=i,
                                id=page["id"],
                                panel=s.PANELS[2],
                                article=article["id"],
                                passage=paper,
                                questions=pair,
                                areas=dict(
                                    grid=area,
                                    serif=layout,
                                    jpeg=scaled,
                                    book=justified,
                                    border=shifted(scaled),
                                ),
                            )
                        )
                    request = dict(
                        i=i,
                        id=page["id"],
                        panel=s.PANELS[i // g.N],
                        media=media,
                        questions=[dict(id=v["id"], q=v["q"]) for v in pair],
                    )
                    if i < len(items):
                        assert request == items[i]
                    media["border"] = c.digest(s.padded(photo))
                    entries.append(request)
                    if i % 32 == 31:
                        print(i + 1, round(c.cost(t)["wall_s"], 2), flush=True)

        files = {g.IMAGES: c.install(s.W / g.IMAGES, write)}
        assert len(seen) == len(gold) * len(g.FORMS)
        assert len(entries) == len({r["id"] for r in entries}) == len(items) + len(gold)
        assert len(entries) * 2 == len(
            {p["id"] for r in entries for p in r["questions"]}
        )
        files[g.SOURCE] = c.rows(s.W / g.SOURCE, entries)
        files[g.GOLD] = c.rows(s.W / g.GOLD, gold)
        with s.photos(dict(files=files)) as one:
            assert list(s.rows(dict(files=files), g.SOURCE)) == entries
            for r in entries:
                for k in s.FORMS:
                    one(r, k)
        s.finish(
            "reservation",
            t,
            b | c.pins([manifest]),
            files=files,
            qualified=len(gold) >= 64,
            n=len(entries),
            questions=len(entries) * 2,
            guard=counts,
            articles={k: sum(r["panel"] == k for r in entries) for k in s.PANELS},
            retained=len(items),
            new_images=len(seen),
            extra=stats,
        )


if __name__ == "__main__":
    main()
