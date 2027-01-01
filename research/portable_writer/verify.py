"""Replay every cut, ink address, source route and complete terminal decision."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image
from equisymbol.ink_translation.reading import Input
from equisymbol.paired_stream import PairedStrip
from research.ink_translation import book
from . import emit, study as s
from .study import c, trained

ARMS = ("same", "dense", "fresh")


def image_agrees(src, rectangles, packet):
    assert rectangles and len(packet) == len(rectangles)
    for cell, rect in zip(packet.original.cells, rectangles, strict=True):
        x, y, r, b = rect[:4]
        assert 0 <= x < r <= src.width and 0 <= y < b <= src.height
        assert (cell.width, cell.height) == (r - x, b - y)
        assert cell.rgba == src.crop((x, y, r, b)).tobytes()


def checked(archive, record, seen):
    if record is None:
        return None
    loaded = archive.read(record + ".eqr")
    assert c.digest(loaded) == record
    seen.add(record)
    return loaded


def one_case(i, job, old, archive, seen, pipe, reverse, counts):
    first = None
    h, raw, packet = old
    assert i >= 0 and all(
        job[k] == h[k] for k in ("panel", "photo", "order", "group", "domain")
    )
    assert job["initial"] == h["picture"]["packet"] and packet == checked(
        archive, job["initial"], seen
    )
    with Image.open(BytesIO(raw)) as pic:
        original = pic.convert("RGBA")
    assert job["dense"].get("source") == job["fresh"].get("source")
    if packet is not None:
        first = pipe.inspect(packet)
        assert (
            first.runs == h["picture"]["runs"]
            and list(first.marks) == h["picture"]["marks"]
        )
        image_agrees(original, h["picture"]["cuts"], first.paired)
    for arm in ARMS:
        v = job[arm]
        counts[arm + "_" + v["status"]] += 1
        if v["status"] == "unread":
            assert not v.get("source") and not v.get("output")
            if arm == "same":
                assert not packet
            continue
        page = checked(archive, v["source"], seen)
        source = pipe.inspect(page)
        if arm == "same":
            assert first is not None
            for name in ("original", "reading"):
                assert (
                    getattr(source.paired, name).fingerprint
                    == getattr(first.paired, name).fingerprint
                )
        if arm == "fresh":
            image_agrees(original, v["cuts"], source.paired)
            counts["new_source_cells"] += len(source.paired)
            if packet is not None:
                counts["same_optical_pixels"] += int(
                    source.paired.reading.fingerprint
                    == first.paired.reading.fingerprint
                )
                counts["same_runs"] += int(first.runs == source.runs)
        if v["status"] == "unwritable":
            assert source.status != "ready" or not any(
                z not in (32, 127) for z in source.marks
            )
            assert not v.get("output")
            continue
        assert v["status"] == source.status == "ready"
        seq = v["actions"]
        assert v["stop"] in ("limit", "eos")
        assert (len(seq) == 128) == (v["stop"] == "limit") and len(seq) <= 128
        packet_out = checked(archive, v["output"], seen)
        assert bool(seq) == bool(packet_out)
        if packet_out:
            body = PairedStrip.loads(packet_out)
            for strip in (body.original, body.reading):
                assert len(strip.cells) == len(seq)
                native = [reverse[(a.width, a.height, a.rgba)] for a in strip.cells]
                assert native == seq
            assert pipe.ink.reopen(packet_out) == seq
        assert v["text"] == "".join(pipe.ink.names[q] for q in seq)
        natural = bool(v["text"].strip()) and v["stop"] == "eos"
        if arm == "dense":
            trace = v["trace"]
            assert (
                trace["input_sha256"] == v["source"]
                and trace["output_sha256"] == v["output"]
            )
            assert (
                trace["complete"] == natural
                and trace["edited"] == 0
                and trace["glyphs"] == len(seq)
            )
            (part,) = trace["parts"]
        else:
            (part,) = v["parts"]
            assert (
                v["anonymous"] == 0
                and v["complete"] == natural
                and part["ids"] == source.runs
            )
            assert v["unknown"] == source.marks.count(127)
            assert v["decisions"] == seq + ([1] if v["stop"] == "eos" else [])
            assert v["elapsed"] >= v["write_ms"] >= v["encoder"] + v["decoder"] >= 0
        assert part["inputs"] == len(source.runs) and part["edits"] == 0
        assert part["stop"] == v["stop"] and part["source_marks"] == [
            0,
            len(source.marks),
        ]
        assert part["target_marks"] == [0, len(seq)]
        assert part["empty"] == bool(not v["text"].strip())
        counts[arm + "_packets"] += int(bool(packet_out))
        counts[arm + "_marks"] += len(seq)
        counts[arm + "_steps"] += len(seq) + int(v["stop"] == "eos")
    return True


def main(pin):
    t, b = s.begin(
        "verification",
        c.check(s.path("outputs"), pin),
        s.R / "verify.py",
        s.R / "emit.py",
        s.R / "session.py",
        *emit.SOURCE,
        trained.R / "book.py",
        trained.R / "read.py",
        "equisymbol/paired_stream.py",
        "radial/stream_folio.py",
    )
    d = s.read("outputs", pin)
    ex = s.read("export", d["export"])
    pipe = Input(c.read(trained.file(trained.read("book", ex["book"]), book.FILE)))
    reverse = {
        (cell.width, cell.height, cell.rgba): k
        for k, cell in enumerate(pipe.ink.picture)
        if k >= 2
    }
    assert len(reverse) == 8286
    tally = {}
    seen = set()
    n = 0
    with ZipFile(s.file(d, emit.PACKETS)) as archive:
        for i, (job, old) in enumerate(
            zip(s.rows(d, emit.RECORDS), emit.sources(ex), strict=True)
        ):
            counts = tally.setdefault(job["panel"], Counter())
            assert one_case(i, job, old, archive, seen, pipe, reverse, counts)
            counts["cases"] += 1
            n += 1
        assert set(archive.namelist()) == {r + ".eqr" for r in seen}
        assert len(archive.namelist()) == len(seen) == d["init"]["packets"]
    assert n == d["segments"] == 372
    print(n, len(seen), flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        export=d["export"],
        segments=n,
        packets=len(seen),
        tallies=tally,
        checked=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
