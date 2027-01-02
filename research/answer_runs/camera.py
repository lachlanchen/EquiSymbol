"""Expose both physical layers, without questions or answers influencing cropping."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from equisymbol.coherent_reading import installation
from equisymbol.coherent_reading.reader import Reader
from equisymbol.paired_stream import PairedStrip
from research.coherent_reading import emit as control
from research.reading_order import reserve as other
from tools.read_glyphs import ENGINE
from pathlib import Path
from . import study as s
from .study import c

SOURCES = "sources.jsonl.gz"
FIELDS = "fields.jsonl.gz"
INK = "readings.zip"


def cases():
    yield from control.cases()
    doc = s.xq.read("reservation", s.IDENTITY["xquad"])
    assert doc["questions"] == 96
    with ZipFile(s.xq.file(doc, other.IMAGES)) as z:

        def locate(k):
            return control.get(z, k) if k else None

        for r in s.xq.rows(doc, other.SOURCES):
            for i, q in enumerate(r["zh"]["questions"]):
                key = dict(
                    part="xquad",
                    lang="en",
                    group=r["group"],
                    side=i,
                    p=r["en"]["page"],
                    q=q,
                )
                yield key, locate(key["p"]), locate(q)


def process(reader, z, stats, records):
    def parse(key, x):
        if x is None:
            assert key is None
            stats["unavailable"] += 1
            return None
        assert c.digest(x.encode() if isinstance(x, str) else x) == key
        if key in records:
            stats["repeated"] += 1
            return records[key]["packet"]
        start = perf_counter()
        field = dict(
            source=key, kind="text" if isinstance(x, str) else "print", packet=None
        )
        try:
            answer = reader.read(control.open_ink(x))
        except ValueError as exc:
            field.update(error=str(exc)[:128])
            stats["error"] += 1
        else:
            seal = c.digest(answer.eqr)
            seen = PairedStrip.loads(answer.eqr)
            assert seal == answer.record["eqr_sha256"]
            field.update(
                packet=seal,
                count=len(seen),
                original=answer.record["original"]["sha256"],
                reading=answer.record["proposed"]["sha256"],
            )
            name = seal + ".eqr"
            if name not in z.NameToInfo:
                z.writestr(ZipInfo(name), answer.eqr)
            stats[field["kind"]] += 1
            stats["glyphs"] += len(seen)
        field.update(seconds=perf_counter() - start)
        records[key] = field
        return field["packet"]

    for i, (key, p, q) in enumerate(cases()):
        px = parse(key["p"], p)
        qx = parse(key["q"], q)
        stats[key["part"]] += 1
        if i % 100 == 0:
            print(i, key["part"], stats["glyphs"], len(records), flush=True)
        yield dict(index=i, case=key, page=px, question=qx)


def main(plan, app, extra):
    assert (plan, app, extra) == (s.PLAN, installation.BROWSER, s.IDENTITY["xquad"])
    e = s.camera.E
    t, b = s.begin(
        "camera",
        s.R / "camera.py",
        s.camera.R / "emit.py",
        s.xq.R / "reserve.py",
        c.check(s.camera.path("browser"), app),
        c.check(s.xq.path("reservation"), extra),
        "tools/read_glyphs.py",
        *(f.relative_to(Path.cwd()) for f in ENGINE),
        *(
            e / k
            for k in (
                "reader.py",
                "__init__.py",
                "installation.py",
                "restore.py",
                "join.js",
                "bundle.py",
            )
        ),
        "docs/read-page.html",
        "equisymbol/paired_stream.py",
    )
    staff = Counter()
    fields = {}
    files = {}
    with Reader() as reader:

        def collect(fp):
            with ZipFile(fp, "w") as z:
                files[SOURCES] = c.rows(
                    s.W / SOURCES, process(reader, z, staff, fields)
                )

        files[INK] = c.install(s.W / INK, collect)
        files[FIELDS] = c.rows(s.W / FIELDS, fields.values())
        patch = reader.patch
    assert len(list(c.consume(s.W / SOURCES, files[SOURCES]))) == control.TOTAL + 96
    print(dict(staff), flush=True)
    s.finish(
        "camera",
        t,
        b,
        files=files,
        inputs=control.TOTAL + 96,
        fields=len(fields),
        patch=patch,
        counts=dict(staff),
        reader=app,
        xquad=extra,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
