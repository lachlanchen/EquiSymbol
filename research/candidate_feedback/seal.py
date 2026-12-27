"""Authenticate actual sources, original answer carriers and the nine readings."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile
from equisymbol.branches import forms
from radial.stream_folio import png
from research.branch_reading.seal import verify
from . import study as b, release
from .study import c


def main(pin):
    t, bound = b.begin(
        "seal",
        b.b.R / "seal.py",
        b.path("write"),
        b.R / "seal.py",
        b.R / "write.py",
        *release.code(),
    )
    meta = b.read("write", pin)
    release.same(meta["roster"], meta["fits"])
    questions = release.questions(meta["roster"])
    turns = c.consume(b.W / "predictions.gz", meta["files"]["predictions.gz"])
    seen = set()
    verified = []
    start = perf_counter()
    tally = Counter()
    with ZipFile(c.check(b.W / "pictures.zip", meta["files"]["pictures.zip"])) as z:

        def fetch(key, suffix):
            filename = key + suffix
            raw = z.read(filename)
            assert c.digest(raw) == key
            seen.add(filename)
            return raw

        for i, row in enumerate(questions):
            for face in range(2):
                item = next(turns)
                assert item["face"] == face and all(
                    item[k] == row[k] for k in ("id", "doc", "genre")
                )
                assert set(item["arms"]) == set(release.ARMS)
                views = {}
                for method in ("page", "reverse"):
                    view, bands = forms.print_page(
                        release.cuts(method, row["fields"]), face
                    )
                    assert fetch(item[method], ".png") == png(view)
                    views[method] = view, bands
                ink = {}
                for arm, r in item["arms"].items():
                    ink[arm] = verify(
                        r,
                        *views["reverse" if arm == "reverse" else "page"],
                        fetch,
                        arm,
                    )
                    tally[arm + ("/valid" if ink[arm] else "/lost")] += 1
                verified.append(dict(id=row["id"], face=face, ink=ink))
            if i % 200 == 199:
                print("verified", i + 1, round(perf_counter() - start, 2), flush=True)
        assert next(turns, None) is None
        assert len(seen) == len(z.infolist()) and seen == set(z.namelist())
    assert len(verified) == meta["views"] and sum(tally.values()) == meta["replies"]
    proof = c.rows(b.W / "visual.gz", verified)
    b.emit(
        "seal",
        t,
        bound,
        write=pin,
        visual=proof,
        views=len(verified),
        files=len(seen),
        checked=dict(tally),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
