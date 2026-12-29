"""Authenticate the next image/question families without inspecting targets."""

from base64 import b64encode
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np
from research.document_eye import raw, reserve as src, evidence
from research.reading_library import roster
from . import study as h, population as data
from .study import c, z, previous


def main(prior_pin, stream_pin, package_pin):
    ts, b = h.start(
        "reservation",
        h.R / "reserve.py",
        h.R / "population.py",
        previous.R / "roster.py",
        previous.path("roster"),
        z.R / "reserve.py",
        z.R / "raw.py",
        z.R / "evidence.py",
        z.R / "streams.py",
        z.R / "atlas.py",
        z.parent.R / "origin.py",
        src.origin.FONT,
    )
    prior, middle = previous.collection(prior_pin)
    first = z.read("reservation", previous.PRIOR)
    prefix = evidence.units(first) + middle
    assert len(prefix) == 256 + previous.N
    dev = list(z.lines(first, "dev.gz"))
    wanted = {u["image"] for u in dev if u["excluded"] in ([], ["after_limit"])}
    assert prior["archive"] == first["archive"]
    images = {}
    for _, name, raw_bytes in raw.blocks(z.source(first["archive"]), ("dev",)):
        if name in wanted:
            assert name not in images or images[name] == raw_bytes
            images[name] = raw_bytes
    assert images.keys() == wanted
    fresh, seen, excluded = roster.keep(dev, images, prefix, needed=h.N)
    assert len({d["sha"] for d in fresh}) == len(fresh)
    assert all(d["excluded"] == ["after_limit"] for d in fresh)
    train = 0
    for r in z.lines(first, "train.gz"):
        if r["allowed"]:
            train += 1
            keys = {
                ("file", r["image"]),
                ("hash", r["sha"]),
                ("question", src.normalize(r["question"])),
            }
            if r["url"]:
                keys.add(("url", r["url"]))
            if len(r["question"]) <= 96 and (photo := src.glyphs(r["question"])):
                keys.add(("picture", c.digest(photo)))
            assert not seen.intersection(keys)
    assert train == first["allowed"]["n"]
    packets = [
        dict(
            index=i,
            q=b64encode(src.glyphs(x["question"])).decode("ascii"),
            **{
                key: x[key] for key in ("i", "row", "qid", "rank", "ink", "sha", "size")
            },
        )
        for i, x in enumerate(fresh)
    ]

    def write(f):
        with ZipFile(f, "w") as archive:
            for x in fresh:
                archive.writestr(ZipInfo(x["sha"]), images[x["image"]])

    pack = z.read("package", package_pin)
    assert (
        pack["files"] and z.read("streams", stream_pin)["reservation"] == previous.PRIOR
    )
    photos = data.Training(stream_pin)
    counts, scope = photos.inspect()
    assert scope["pages"] == first["allowed"]["photos"] and scope["assigned"] > 0
    files = {
        h.PHOTOS: c.install(h.W / h.PHOTOS, write),
        h.CASES: c.rows(h.W / h.CASES, packets),
        h.HIST: c.install(
            h.W / h.HIST, lambda f: np.save(f, counts, allow_pickle=False)
        ),
    }
    with ZipFile(c.check(h.W / h.PHOTOS, files[h.PHOTOS])) as check:
        assert check.namelist() == [u["sha"] for u in packets]
        for i, u in enumerate(c.consume(h.W / h.CASES, files[h.CASES])):
            assert (
                packets[i] == u
                and previous.pixel(check, u) == images[fresh[i]["image"]]
            )
    assert np.array_equal(np.load(h.W / h.HIST, allow_pickle=False), counts)
    h.publish(
        "reservation",
        ts,
        b,
        files=files,
        prior=prior_pin,
        archive=first["archive"],
        earlier=len(prefix),
        streams=stream_pin,
        package=package_pin,
        checked=train,
        n=len(packets),
        qualified=len(packets) >= h.MINIMUM,
        excluded=excluded,
        population=scope,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
