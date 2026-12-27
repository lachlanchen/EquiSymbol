"""Close every stop, input and delivered file in one immutable archive."""

import sys
from zipfile import ZipFile, ZipInfo
import numpy as np
from . import release as r, study as o
from .study import c


def main(pin):
    t, bound = o.begin(
        "seal", o.R / "seal.py", o.path("write"), o.path("roster"), *r.INTERNAL
    )
    deliver(pin, t, bound)


def deliver(pin, t, bound, study=o, restore=r.restore):
    written = study.read("write", pin)
    roster = o.read("roster", written["roster"])
    table = np.load(o.file(roster, "tiles.npy"), allow_pickle=False)
    known = set(map(bytes, table))
    assert len(known) == len(table)
    surfaces = {}
    sent = set()
    counts = [0, 0]

    def pack(fd):
        with ZipFile(fd, "w") as archive:
            for doc, (key, p, q) in zip(
                study.content(written, "decisions.gz"), r.views(roster), strict=True
            ):
                counts[0] += 1
                for arm, rec, raw in restore(doc, key, p, q, table, known):
                    counts[1] += 1
                    digest = rec["display"]
                    if digest not in surfaces:
                        eqg, png, boxes = r.emit(raw)
                        payload = dict(
                            eqg=c.digest(eqg), png=c.digest(png), boxes=boxes
                        )
                        surfaces[digest] = payload
                        for field, val in (("eqg", eqg), ("png", png)):
                            name = payload[field] + "." + field
                            if name not in sent:
                                archive.writestr(ZipInfo(name), val)
                                sent.add(name)
                if counts[0] % 200 == 0:
                    print(counts, len(surfaces), "distinct", flush=True)

    files = {"ink.zip": c.install(study.W / "ink.zip", pack)}
    files["packets.gz"] = c.rows(
        study.W / "packets.gz",
        (dict(display=h, **payload) for h, payload in surfaces.items()),
    )
    assert counts == [written["presentations"], written["outputs"]]
    with ZipFile(study.file(dict(files=files), "ink.zip")) as archive:
        assert len(archive.namelist()) == len(sent) and set(archive.namelist()) == sent
        for i, rec in enumerate(study.content(dict(files=files), "packets.gz"), 1):
            assert rec["display"] == c.digest(r.archive(archive, rec))
            if i % 1000 == 0:
                print(i, "physical reads", flush=True)
    assert i == len(surfaces)
    study.publish(
        "seal",
        t,
        bound,
        write=pin,
        roster=written["roster"],
        fits=written["fits"],
        files=files,
        distinct=i,
        archive_members=len(sent),
        presentations=counts[0],
        outputs=counts[1],
        bytes=(study.W / "ink.zip").stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
