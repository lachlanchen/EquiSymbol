"""Run five frozen readers on the same eight public authored notices."""

import sys
from io import BytesIO
from zipfile import ZipFile

from equisymbol.branches import forms
from radial.stream_folio import png
from research.branch_reading.notices import INPUT, RULE
from research.branch_reading.seal import verify
from . import release, study as a
from .study import b, c


def main(pin):
    config = b.A / "notices.json"
    rules = b.A / "notices.md"
    t, bound = a.begin(
        "notices",
        c.check(config, INPUT),
        c.check(rules, RULE),
        a.R / "notices.py",
        b.R / "notices.py",
        b.R / "seal.py",
        a.path("write"),
        *release.code(),
    )
    meta = a.read("write", pin)
    models = release.models(meta["roster"], meta["fits"], device="cpu")
    source = c.orjson.loads(config.read_bytes())
    assert len(source) == 8
    rows = []
    pack = BytesIO()
    target = a.A / "notices.zip"
    with ZipFile(pack, "w") as z:
        archive = release.Archive(z)
        for i, r in enumerate(source):
            for face in (0, 1):
                im, _ = forms.print_page([r["p"], r["q"], *r["options"]], face)
                arms = {k: archive.pack(models[k].read(im)) for k in release.MODES}
                rows.append(
                    dict(
                        number=i + 1,
                        face=face,
                        source=archive.add(png(im), ".png"),
                        arms=arms,
                    )
                )
    with ZipFile(pack) as z:

        def fetch(name, ext):
            x = z.read(name + ext)
            assert c.digest(x) == name
            return x

        for row in rows:
            r = source[row["number"] - 1]
            im, bands = forms.print_page([r["p"], r["q"], *r["options"]], row["face"])
            assert png(im) == fetch(row["source"], ".png")
            for k, out in row["arms"].items():
                ink = verify(out, im, bands, fetch, k)
                out.update(ink=ink, solved=ink and r["correct"] == out["choice"])
    totals = {}
    for k in models:
        hits = [row["arms"][k]["solved"] for row in rows]
        totals[k] = dict(
            prints=sum(hits),
            both=sum(a1 and b1 for a1, b1 in zip(hits[::2], hits[1::2], strict=True)),
        )
    with target.open("xb") as f:
        f.write(pack.getvalue())
    a.emit(
        "notices",
        t,
        bound,
        write=pin,
        rows=rows,
        totals=totals,
        archive=c.digest(target.read_bytes()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
