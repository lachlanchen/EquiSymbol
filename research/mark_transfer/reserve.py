"""Take the next distinct cases in the previous fixed order."""

from base64 import b64encode
from zipfile import ZipFile, ZipInfo
import sys

from research.document_eye import raw, evidence, reserve as src
from research.reading_library import roster
from . import study as h
from .study import prior, previous, z, c


def select(first, former):
    dev = list(z.lines(first, "dev.gz"))
    wanted = {r["image"] for r in dev if r["excluded"] in ([], ["after_limit"])}
    images = {}
    for _, k, data in raw.blocks(z.source(first["archive"]), ("dev",)):
        if k in wanted:
            assert k not in images or images[k] == data
            images[k] = data
    assert set(images) == wanted
    fresh, seen, counts = roster.keep(dev, images, former, needed=h.N)
    assert all(r["excluded"] == ["after_limit"] for r in fresh)
    total = 0
    for train in z.lines(first, "train.gz"):
        if train["allowed"]:
            total += 1
            keys = {
                ("file", train["image"]),
                ("hash", train["sha"]),
                ("question", src.normalize(train["question"])),
            }
            if train["url"]:
                keys.add(("url", train["url"]))
            if len(train["question"]) <= 96 and (
                visual := src.glyphs(train["question"])
            ):
                keys.add(("picture", c.digest(visual)))
            assert not keys.intersection(seen)
    assert total == 11105
    return fresh, images, counts, total


def main(pin):
    tick, bound = h.start(
        "reservation",
        h.R / "reserve.py",
        z.R / "reserve.py",
        z.R / "evidence.py",
        previous.path("roster"),
        previous.R / "roster.py",
        z.parent.R / "origin.py",
        src.origin.FONT,
    )
    before, third = prior.sources(pin)
    second, middle = previous.collection(before["prior"])
    head = z.read("reservation", previous.PRIOR)
    former = evidence.units(head) + middle + third
    assert (
        len(former) == 256 + 512 + 384
        and before["archive"] == head["archive"] == second["archive"]
    )
    fresh, images, counts, n = select(head, former)
    records = [
        dict(
            index=i,
            q=b64encode(src.glyphs(r["question"])).decode("ascii"),
            **{k: r[k] for k in ("i", "row", "qid", "rank", "ink", "sha", "size")},
        )
        for i, r in enumerate(fresh)
    ]

    def pack(f):
        with ZipFile(f, "w") as bank:
            for r in fresh:
                bank.writestr(ZipInfo(r["sha"]), images[r["image"]])

    files = {
        h.CASES: c.rows(h.W / h.CASES, records),
        h.PHOTOS: c.install(h.W / h.PHOTOS, pack),
    }
    saved = dict(files=files)
    assert records == list(h.rows(saved, h.CASES))
    with ZipFile(h.file(saved, h.PHOTOS)) as bank:
        for r, u in zip(fresh, records, strict=True):
            assert previous.pixel(bank, u) == images[r["image"]]
    h.publish(
        "reservation",
        tick,
        bound,
        files=files,
        earlier=len(former),
        before=pin,
        archive=head["archive"],
        package=before["package"],
        checked=n,
        excluded=counts,
        n=len(records),
        qualified=len(records) >= h.MINIMUM,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
