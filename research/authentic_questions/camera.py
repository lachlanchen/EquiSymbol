"""Photograph the reserved paragraphs and questions before loading either writer."""

import sys
from collections import Counter
from zipfile import ZipFile, ZipInfo
from time import perf_counter
from equisymbol.coherent_reading.reader import Reader
from equisymbol.paired_stream import PairedStrip
from research.answer_runs import camera
from . import study as s, enroll
from .study import c, previous

CODE = [*enroll.CODE, s.R / "camera.py"]


def process(reader, z, source, stats, seen):
    with ZipFile(s.file(source, enroll.IMAGES)) as raw:

        def parse(key):
            if key is None:
                stats["missing"] += 1
                return None
            if key in seen:
                stats["duplicate"] += 1
                return seen[key]["packet"]
            original = raw.read(key + ".png")
            assert c.digest(original) == key
            tick = perf_counter()
            rec = dict(source=key, packet=None)
            try:
                tape = reader.read(camera.control.open_ink(original))
            except ValueError as exc:
                rec["error"] = type(exc).__name__
                stats["error"] += 1
            else:
                pin = c.digest(tape.eqr)
                assert pin == tape.record["eqr_sha256"]
                view = PairedStrip.loads(tape.eqr)
                stat = tape.record
                rec.update(
                    packet=pin,
                    count=len(view),
                    original=stat["original"]["sha256"],
                    reading=stat["proposed"]["sha256"],
                )
                name = pin + ".eqr"
                if name not in z.NameToInfo:
                    z.writestr(ZipInfo(name), tape.eqr)
                stats["cells"] += len(view)
            rec["seconds"] = perf_counter() - tick
            seen[key] = rec
            return rec["packet"]

        for i, case in enumerate(s.rows(source, enroll.SELECTION)):
            assert i == case["index"]
            a, b = parse(case["p"]), parse(case["q"])
            stats["images"] += 2
            stats["cases"] += 1
            stats["available"] += int(bool(a and b))
            if (i + 1) % 32 == 0:
                print(i + 1, stats["available"], stats["cells"], flush=True)
            yield dict(index=i, case=case, page=a, question=b)
        assert set(raw.namelist()) == {p + ".png" for p in seen}


def main(pin, prior):
    assert prior == s.CAMERA
    record = previous.read("camera", prior)
    t, b = s.begin(
        "camera",
        *CODE,
        *record["bindings"],
        c.check(s.path("course"), pin),
        c.check(previous.path("camera"), prior),
    )
    source = s.read("course", pin)
    assert source["panel"]["qualified"]
    checked = {}
    files = {}
    stats = Counter()
    with Reader() as reader:
        assert reader.patch == record["patch"]

        def one(fp):
            with ZipFile(fp, "w") as z:
                files[camera.SOURCES] = c.rows(
                    s.W / camera.SOURCES, process(reader, z, source, stats, checked)
                )

        files[camera.INK] = c.install(s.W / camera.INK, one)
    assert (
        stats["cases"] == source["panel"]["total"]
        and stats["missing"] == source["missing_images"]
    )
    files[camera.FIELDS] = c.rows(s.W / camera.FIELDS, checked.values())
    s.finish(
        "camera",
        t,
        b,
        course=pin,
        earlier=prior,
        patch=record["patch"],
        reader=record["reader"],
        files=files,
        counts=dict(stats),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
