"""Verify all visual decisions and reconstruct every input field before scoring."""

from base64 import b64decode
from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from radial.stream_folio import Folio, png
from equisymbol.visual_dialogue import print_run, reading, surface, reading_field
from equisymbol.document_eye import pages, companion, mark_transfer as m
from research.reading_glance import seal as earlier
from . import study as h, write as w
from .study import c

SHORT = "prior-limit.gz"


def replay(item, archive, arm):
    assert tuple(sorted(item["files"])) == tuple(sorted(w.CORE))
    files = {k: archive.read(f"{arm}/{k}") for k in item["files"]}
    assert item["files"] == {k: c.digest(v) for k, v in files.items()}
    reported = item["answer"]
    shapes = reading.opaque(files["decisions.eqg"])
    pen = surface.Surface()
    position = 0
    previous = None
    for feedback, (boundary, count, ties) in zip(
        reported["feedback"], reported["boundaries"], strict=True
    ):
        assert not pen.closed and count >= 0 and ties > 0
        stroke = surface.Stroke(
            Folio(shapes.cells[position : position + count]), boundary, ties
        )
        address = pen.book.receive(stroke)
        assert address == feedback
        pen.path.append(stroke)
        pen.ids.append(address)
        pen.closed = address in pen.index.stops
        position += count
        if arm == "ink" and len(pen.path) == 96:
            previous = pen.finish().record()
    assert position == len(shapes) and 1 <= len(pen.path) <= item["limit"] == m.LIMIT
    assert pen.closed or len(pen.path) == m.LIMIT
    result = pen.finish()
    assert c.orjson.loads(c.orjson.dumps(result.record())) == reported
    assert result.displayed.payload == files["written.eqg"]
    assert result.displayed.ink == reading.opaque(files["written.eqg"])
    image, boxes = print_run.proof(result.displayed.ink)
    assert (
        png(image) == files["written.png"]
        and [list(q) for q in boxes] == item["rectangles"]
    )
    return previous or reported


def unpack(blob, kind):
    return np.frombuffer(b64decode(blob, validate=True), kind)


def photo(bank, u):
    im = pages.photo(h.previous.pixel(bank, u))
    assert list(im.size) == u["size"]
    return im


def question(u):
    canvas, _ = print_run.proof(
        pages.printed(u["binary"]), width=1024, margin=0, leading=4
    )
    return pages.matte(canvas)


def check_views(row, bank, items, counts):
    i = row["index"]
    images = {k: photo(bank, items[k]) for k in (i, (i + 1) % len(items))}
    questions = {k: question(items[k]) for k in images}
    info = row["views"]
    assert set(info) == set(w.VIEWS)
    inputs = {}
    for mode in w.VIEWS:
        p = (i + int(mode == "other_p")) % len(items)
        q = (i + int(mode == "other_q")) % len(items)
        frame = info[mode]
        assert frame["photo"] == p and frame["asked"] == q
        assert frame["original"] == pages.identity(images[p]) and frame[
            "question"
        ] == pages.identity(questions[q])
        sites = frame["sites"]
        boxes = unpack(frame["box"], "<i4").reshape(sites, 4)
        probs = unpack(frame["probability"], "<f8")
        shot = m.arrange(images[p], questions[q], boxes, probs)
        assert (
            shot.plan.record() == frame["plan"]
            and pages.identity(shot.picture) == frame["view"]
        )
        assert shot.field.describe() == frame["field"]
        assert np.array_equal(shot.field.signal(), unpack(frame["signal"], "<f4"))
        counts["visible"] += earlier.verify_band(boxes, probs, shot.plan)
        counts["sites"] += sites
        counts["all_zero"] += int(not shot.field.signal().any())
        counts["plans"] += 1
        inputs[mode] = shot
    assert info["same"]["box"] == info["other_q"]["box"]
    return inputs


def audit(raw, album, units):
    counts = Counter()
    ledger = list(h.rows(raw, w.LOG))
    assert len(ledger) == len(units) and len(raw["files"]) == len(units) + 1
    tail = []
    for i, (u, meta) in enumerate(zip(units, ledger, strict=True)):
        key = w.name(i)
        assert meta["index"] == i and meta["digest"] == raw["files"][key]
        path = h.file(raw, key)
        with ZipFile(path) as arc:
            record = c.orjson.loads(arc.read("request.json"))
            assert record["stamp"] == raw["stamp"]
            assert record["order"] == list(w.rotate(i))
            assert record["index"] == i and record["source"] == u["sha"]
            assert set(record["arms"]) == set(h.ARMS)
            assert len(arc.namelist()) == 1 + len(h.ARMS) * len(w.CORE)
            pictures = check_views(record, album, units, counts)
            for name in h.ARMS:
                arm = record["arms"][name]
                view, kind, version = w.scenario(name)
                shot = pictures[view]
                assert arm["writer"] == kind
                assert arm["view"] == pages.identity(shot.picture) and arm[
                    "question"
                ] == pages.identity(shot.question)
                assert arm["budget"] == m.BUDGET
                assert arm["version"] == (version if kind == "field" else "off")
                assert arm["signal"] == m.identity(
                    m.signal_version(shot.field.signal(), arm["version"])
                )
                shape = [
                    list(reading_field.grid(shot.picture.size, m.BUDGET)),
                    list(reading_field.grid(shot.question.size, 384)),
                ]
                assert (
                    arm["grids"] == shape
                    and arm["page_positions"] == np.prod(shape[0])
                    and arm["question_positions"] == np.prod(shape[1])
                )
                short = replay(arm, arc, name)
                if name == "ink":
                    assert len(short["feedback"]) == min(
                        96, len(arm["answer"]["feedback"])
                    )
                    tail.append(dict(index=i, answer=short))
                counts["calls"] += 1
                counts["decisions"] += len(arm["answer"]["feedback"])
        if (i + 1) % 20 == 0:
            print(i + 1, counts["calls"], counts["decisions"], flush=True)
    assert counts["calls"] == raw["calls"] == len(units) * len(h.ARMS)
    return dict(counts), tail


def main(pin):
    t, b = h.start(
        "seal",
        h.R / "write.py",
        h.R / "seal.py",
        h.path("write"),
        h.path("fit"),
        "research/reading_glance/seal.py",
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/print_run.py",
    )
    raw = h.read("write", pin)
    assert raw["limit"] == 256 and raw["request"] == companion.REQUEST
    _, roster = w.current(raw["fit"])
    data, units = h.sources(roster)
    assert roster == raw["reservation"] and raw["inputs"] == len(units)
    with ZipFile(h.file(data, h.PHOTOS)) as album:
        counts, old = audit(raw, album, units)
    files = {SHORT: c.rows(h.W / SHORT, old)}
    assert list(h.rows(dict(files=files), SHORT)) == c.orjson.loads(c.orjson.dumps(old))
    h.publish(
        "seal",
        t,
        b,
        write=pin,
        fit=raw["fit"],
        reservation=roster,
        counts=counts,
        replies=raw["files"],
        files=files,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
