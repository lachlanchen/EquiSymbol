"""Run one CPU copy of the terminal page model. Keep the spelling reference closed."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
from PIL import Image

from radial import stream_page_fill as product
from radial.stream_folio import Glyph, Folio
from radial.stream_exchange import dumps, loads
from research import reserve_stream_page_fill as source
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows

FOLDER = source.PRIVATE / "output"
FREEZE = source.PUB / "freeze.json"
SCRIPT = "research/emit_stream_page_fill.py"
FILES = (
    SCRIPT,
    source.SCRIPT,
    "radial/stream_page_fill.py",
    "radial/fill_glyphs.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_reading_pixels.py",
    "radial/stream_typebank.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_scalar.py",
    "radial/stream_picture_check.py",
    "radial/stream_folio.py",
    "radial/stream_tape.py",
    "radial/stream_exchange.py",
)
ARMS = ("hidden", "reverse", "paper", "visible")
RAW = ("pictures.zip", "decisions.jsonl.gz")


def contract(roster, pin):
    product.receipt(pin)
    return dict(roster=roster, replay=pin, code={k: sha(k) for k in FILES}, protocol=source.RULE)


def controls(page, sites):
    holes = set(sites)
    order = [k for k in range(len(page)) if k not in holes]
    reversed_visible = dict(zip(order, order[::-1], strict=True))
    white = Glyph.from_image(Image.new("L", (31, 34), 255))
    extra = Glyph.from_image(Image.new("RGB", (21, 7), (56, 98, 4)))
    a = Folio(tuple(white if i not in holes else c for i, c in enumerate(page.cells)))
    b = page.take(reversed_visible.get(k, k) for k in range(len(page)))
    alternative = Folio(tuple(extra if i in holes else c for i, c in enumerate(page.cells)))
    return {"hidden": page, "reverse": b, "paper": a, "visible": page}, alternative


def execute(page, order, draw, head, joint, output, tag, clock):
    controls_here, noise = controls(page, order)
    active = perf_counter()
    other = draw.render(noise, order)
    clock["replaced"] += perf_counter() - active
    logs = {}
    for mode, physical in controls_here.items():
        t = perf_counter()
        paint = draw.render(physical, [] if mode == "visible" else order, sites=order)
        clock[mode] += perf_counter() - t
        name = f"{tag}/{mode}.png"
        output.writestr(ZipInfo(name), paint.marks)
        # The spelling call consumes only the visible sheet that was just written.
        t = perf_counter()
        sheet = output.read(name)
        text = head.read(sheet)
        clock["name"] += perf_counter() - t
        assert text.image == source.h(sheet) and text.image == source.h(paint.marks)
        assert len(text.scalar) == len(order)
        logs[mode] = dict(scalar=text.scalar, logp=text.logp, png=text.image)
        if mode == "hidden":
            if other != paint:
                raise ArithmeticError("Changing a covered picture affected its answer")
            t = perf_counter()
            reply = paint.apply(page)
            code = dumps(joint.encode(reply))
            out = joint.read(loads(code, joint)).cells.strip_labels()
            frame = reply.framed(columns=32)
            assert out == reply == Folio.read(frame)
            assert product.as_sheet(reply.take(order)) == sheet
            holes = set(order)
            assert all(c == reply.cells[i] for i, c in enumerate(page.cells) if i not in holes)
            for kind, raw in (("eqg", code), ("png", frame)):
                output.writestr(ZipInfo(f"{tag}/returned.{kind}"), raw)
            clock["packet"] += perf_counter() - t
            checks = dict(
                same_after_replacement=source.h(other.marks),
                packet=source.h(code),
                returned=source.h(frame),
                ink=reply.fingerprint,
                retained=len(reply) - len(holes),
            )
    return dict(calls=logs, control=checks)


def validate(freeze):
    if not __debug__ or not freeze or sha(FREEZE) != freeze:
        raise ValueError("Authenticate every reply before scoring")
    info = read(FREEZE)
    assert info["bindings"] == contract(info["bindings"]["roster"], info["bindings"]["replay"])
    assert {k: sha(FOLDER / k) for k in RAW} == info["files"]
    outputs = list(load_rows(FOLDER / RAW[1], info["files"][RAW[1]]))
    roster = source.enrolled(info["bindings"]["roster"])
    assert len(outputs) == info["requests"] == len(roster) * 2
    for i, q in enumerate(outputs):
        assert (q["index"], q["view"]) == (i // 2, source.VIEWS[i % 2])
        assert q["rank"] == roster[i // 2]["rank"] and tuple(q["calls"]) == ARMS
    return info, roster, outputs


def main(roster, pin):
    start = perf_counter()
    root = cpu()
    if FREEZE.exists() or FOLDER.exists():
        raise FileExistsError("Keep original restoration answers")
    choices = source.enrolled(roster)
    bindings = contract(roster, pin)
    _, joint = source.source.lexicon()
    clocks = Counter()
    t = perf_counter()
    painter = product.Restorer.load(pin)
    clocks["painter"] = perf_counter() - t
    t = perf_counter()
    reader = product.Interpreter.load(pin)
    clocks["interpreter"] = perf_counter() - t
    assert painter.weights == reader.weights
    replies = []
    with TemporaryDirectory(dir=source.PRIVATE) as temp:
        rootdir = Path(temp) / "output"
        rootdir.mkdir()
        with ZipFile(source.PACKET) as book, ZipFile(rootdir / RAW[0], "x") as output:
            for i, row in enumerate(choices):
                for view in source.VIEWS:
                    page = source.load_page(book, row, view)
                    order = tuple(row["holes"][view])
                    assert len(order) == 16
                    response = execute(
                        page, order, painter, reader, joint, output, f"{i}/{view}", clocks
                    )
                    replies.append(dict(index=i, view=view, rank=row["rank"], **response))
                if not (i + 1) % 48:
                    print(i + 1, len(replies), round(perf_counter() - start, 1), flush=True)
        save_rows(rootdir / RAW[1], replies)
        assert bindings == contract(roster, pin)
        info = dict(
            bindings=bindings,
            weights=painter.weights,
            files={k: sha(rootdir / k) for k in RAW},
            requests=len(replies),
            cost=receipt(root, start),
            seconds=clocks,
        )
        assert not info["cost"]["swap_bytes"] and info["cost"]["seconds"] <= 5400
        rootdir.rename(FOLDER)
        write(FREEZE, info)
    print("freeze", sha(FREEZE), info["requests"], info["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
