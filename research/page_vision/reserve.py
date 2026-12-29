"""Reproduce all previous page identities and take the entire eligible remainder."""

from base64 import b64encode
import sys
from zipfile import ZipFile, ZipInfo

from research.reading_library import roster
from research.document_eye import reserve as src, evidence, raw
from . import study as h
from .study import prior, z, previous, m, c


def main(screen):
    t, b = h.start(
        "reservation",
        h.R / "reserve.py",
        z.R / "reserve.py",
        z.R / "evidence.py",
        previous.R / "roster.py",
        src.origin.FONT,
        z.parent.R / "origin.py",
    )
    fourth, latest = m.sources(screen)
    third, old = prior.sources(fourth["before"])
    second, middle = previous.collection(third["prior"])
    head = z.read("reservation", previous.PRIOR)
    past = evidence.units(head) + middle + old + latest
    assert len(past) == 1472 and len(latest) == 320 and len(old) == 384
    assert head["archive"] == second["archive"] == third["archive"] == fourth["archive"]
    items = list(z.lines(head, "dev.gz"))
    names = {r["image"] for r in items if r["excluded"] in ([], ["after_limit"])}
    images = {}
    for _, name, data in raw.blocks(z.source(head["archive"]), ("dev",)):
        if name in names:
            assert name not in images or images[name] == data
            images[name] = data
    assert images.keys() == names
    more, seen, excluded = roster.keep(items, images, past, needed=len(items))
    assert len(more) >= 2 and all(r["excluded"] == ["after_limit"] for r in more)
    n = 0
    for entry in z.lines(head, "train.gz"):
        if entry["allowed"]:
            n += 1
            ids = {
                ("file", entry["image"]),
                ("hash", entry["sha"]),
                ("question", src.normalize(entry["question"])),
            }
            if entry["url"]:
                ids.add(("url", entry["url"]))
            if len(entry["question"]) <= 96 and (
                photo := src.glyphs(entry["question"])
            ):
                ids.add(("picture", c.digest(photo)))
            assert not ids.intersection(seen)
    assert n == 11105
    last = [
        dict(
            index=i,
            q=b64encode(src.glyphs(r["question"])).decode("ascii"),
            **{k: r[k] for k in ("i", "row", "qid", "ink", "rank", "sha", "size")},
        )
        for i, r in enumerate(more)
    ]

    def store(f):
        with ZipFile(f, "w") as archive:
            for r in more:
                archive.writestr(ZipInfo(r["sha"]), images[r["image"]])

    files = {
        h.CASES: c.rows(h.W / h.CASES, last),
        h.PHOTOS: c.install(h.W / h.PHOTOS, store),
    }
    assert last == list(h.rows(dict(files=files), h.CASES))
    with ZipFile(h.file(dict(files=files), h.PHOTOS)) as archive:
        for r, u in zip(more, last, strict=True):
            assert previous.pixel(archive, u) == images[r["image"]]
    h.finish(
        "reservation",
        t,
        b,
        earlier=len(past),
        archive=head["archive"],
        excluded=excluded,
        n=[len(latest), len(old), len(last)],
        training_checked=n,
        screen=screen,
        neighbors=fourth["before"],
        package=fourth["package"],
        streams=third["streams"],
        files=files,
        selection={
            k: [x["sha"] for x in data]
            for k, data in zip(h.SETS, [latest, old, last], strict=True)
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
