"""Recover each page address, point, stop and physical packet before the key opens."""

from dataclasses import replace
import sys
from zipfile import ZipFile

from equisymbol.visual_dialogue import fovea as f
from radial.stream_folio import png
from . import collect as r
from .collect import c, d, ledger, responses, library, subject


def position(image, entry, z, seen, alphabet):
    where = f.Where(**entry["point"])
    if not (0 <= where.visible <= 1 and 0 <= where.weight <= 1.000001):
        raise ValueError("Invalid attention")
    box, crop = f.extract(image, where.x, where.y) if where.accepted else (None, None)
    p = subject.Point(where, box, crop, None)
    if crop is not None:
        raw = png(crop.original())
        sha = c.digest(raw)
        assert sha == entry["file"] and z.read(sha + ".png") == raw
        seen.add(sha)
        p = replace(p, match=alphabet.read(image, where.x, where.y))
    assert p.record() == {k: v for k, v in entry.items() if k != "file"}
    return p


def seal(pin):
    clock = c.start()
    report = r.verify(pin)
    files, _, _, src = r.bind(report["src"], report["locator"], report["base"])
    assert report["bindings"] == files
    book = d.forms.Atlas()
    provided = [name for name, _ in d.matches(book)]
    index = {k: book.alphabet(illustrated=(k == "expanded")) for k in r.ARMS[1:3]}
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
            titles = dict(generated=old)
            a, b = (row["focus"][key] for key in index)
            assert all(a.get(k) == b.get(k) for k in ("point", "box", "crop", "file"))
            for key, abc in index.items():
                titles[key] = (
                    position(image, row["focus"][key], z, seen, abc).title or old
                )
            titles["provided"] = r.Given(provided[2 * case["pair"] + case["side"]])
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
