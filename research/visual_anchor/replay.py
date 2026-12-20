"""Recover each page address, point, stop and physical packet before the key opens."""

from research.open_inscription.replay import position
import sys
from zipfile import ZipFile

from equisymbol.visual_dialogue import anchors
from radial.stream_folio import png
from . import collect as r
from .collect import c, d, ledger, responses, library


def seal(pin):
    clock = c.start()
    report = r.verify(pin)
    files, _, _, src = r.bind(report["src"], report["locator"], report["base"])
    assert report["bindings"] == files
    book = d.forms.Atlas()
    optical = book.alphabet(illustrated=True)
    index = anchors.Index.print(book)
    seen = set()
    calls = 0
    n = 0
    with ZipFile(r.DEST / r.FILES[1]) as z, ZipFile(d.W / "questions.zip") as photos:
        for case, row in zip(
            src["cases"],
            c.consume(r.DEST / r.FILES[0], report["files"][r.FILES[0]]),
            strict=True,
        ):
            assert row["png"] == case["png"]
            image = r.load(case, photos)
            old = responses.replay(z, row["generated"], seen)
            loc = position(image, row["focus"], z, seen, optical)
            find = index.search(image)
            assert row["find"] == c.orjson.loads(c.orjson.dumps(find.record()))
            glob = anchors.point(image, find)
            if glob:
                named = row["found"]
                h = named["file"]
                raw = png(glob.crop.original())
                assert z.read(h + ".png") == raw and c.digest(raw) == h
                seen.add(h)
                assert glob.record() == {k: v for k, v in named.items() if k != "file"}
            else:
                assert row["found"] is None
            first = loc.title or old
            titles = {"local": first, "global": glob.title if glob else first}
            assert row["arms"].keys() == titles.keys()
            cache = {}
            for key, title in titles.items():
                arm = row["arms"][key]
                assert arm["title"] == title.text and arm["complete"] == title.complete
                page, status = library.read_page(book, title)
                assert arm["status"] == status
                if page is None:
                    assert arm["page"] is None and arm["answer"] is None
                else:
                    assert ledger.summary(page) == arm["page"]
                    assert cache.setdefault(page.title, arm) == arm
                    ledger.replay(z, seen, arm["answer"], page)
            calls += len(cache)
            n += 1
            if n % 64 == 0:
                print("replayed", n, len(seen), flush=True)
        assert len(seen) == len(z.namelist()) == report["members"]
    assert n == report["questions"] and calls == report["total"]["calls"]
    out = dict(
        emissions=pin,
        bindings=files,
        questions=n,
        calls=calls,
        members=len(seen),
        files=report["files"],
        cost=c.cost(clock),
    )
    print("seal", c.save(r.SEAL, out), out["cost"])


if __name__ == "__main__":
    seal(*sys.argv[1:])
