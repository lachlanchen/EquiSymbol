"""Read back every frame and the physical cuts before loading references."""

from __future__ import annotations
import os
import sys
from pathlib import Path
from collections import Counter
from radial.ilm.paper import photo
from radial.stream_folio import Folio, Glyph, png
from radial.ilm.language import Lens
from equisymbol import scan_plane as plane, scan_pixels as px
from . import emit as e
from .emit import c, s, app, cap

OUT = e.A / "check.json"
ANSWERS = e.W / "answers.jsonl.gz"


def read_stream(root, metadata):
    fs = metadata["frames"]
    assert fs and metadata["count"] > 0
    cells = Folio.join((root / name).read_bytes() for name in fs)
    assert (
        len(cells) == metadata["count"] and cells.fingerprint == metadata["fingerprint"]
    )
    assert (
        png(cells.canvas(columns=min(16, len(cells))))
        == (root / metadata["preview"]).read_bytes()
    )
    return cells.cells


def recover(out, raw, question, weight, signature):
    report = c.read(out / "result.json", signature)
    assert report["model"] == weight and report["input"] == c.digest(raw)
    assert sorted(report["files"]) == sorted(
        p.name for p in out.iterdir() if p.name != "result.json"
    )
    for key, h in report["files"].items():
        assert Path(key).name == key
        c.check(out / key, h)
    display, dimensions = app.preview(raw)
    assert (
        display == (out / "page.jpg").read_bytes()
        and dimensions == report["dimensions"]
    )
    assert app.html(report) == (out / "index.html").read_bytes()
    assert report["parameters"] == 19291863
    camera = report["camera"]
    assert camera in {"lines", "scan", "unreadable"}
    seen, committed, sites = [], [], []
    if report["length"]:
        if camera == "scan":
            image = px.picture(raw)
        elif camera == "lines":
            image = photo(raw)
        else:
            raise ValueError("No route for original marks")
    for part in report["page"]:
        a, b = part["start"], part["end"]
        assert a == len(sites) and 0 < b - a <= 256
        readings = read_stream(out, part["observed"])
        y = read_stream(out, part["working"])
        assert b - a == len(part["boxes"]) == len(readings) == len(y)
        for cell, box in zip(readings, part["boxes"], strict=True):
            if camera == "scan":
                original = plane.glyph(image, box) if any(box) else plane.atlas()[0]
            else:
                original = Glyph.from_image(image.crop(box))
            assert plane.pixels(original) == plane.pixels(cell)
        seen.extend(readings)
        committed.extend(y)
        sites.extend(part["boxes"])
    assert len(seen) == len(sites) == len(committed) == report["length"]
    (item,) = report["answers"]
    assert item["question"] == question and item["query_hash"] == c.digest(question)
    common = dict(
        camera=camera, page_marks=len(sites), stop=item["stop"], status=item["status"]
    )
    if item["status"] != "ok":
        assert item["stop"] == "missing" and not {"source", "answer", "spelling"} & set(
            item
        )
        return dict(**common, marks=0, answer=None, complete=False, unresolved=0)
    i, j = item["start"], item["end"]
    assert item["stop"] == "interval" and 0 <= i < j <= len(sites) and j - i <= 96
    assert sites[i:j] == item["locations"]
    original = read_stream(out, item["source"])
    work = read_stream(out, item["answer"])
    assert list(original) == seen[i:j] and list(work) == committed[i:j]
    spelling = item["spelling"]
    lens = Lens(tuple(spelling["letters"]))
    assert (
        list(lens.holes) == spelling["holes"]
        and lens.text == spelling["text"]
        and len(lens.cells) == len(work)
    )
    if lens.text is not None:
        raw_signal = (out / spelling["field"]).read_bytes()
        ids = tuple(spelling["tokens"])
        assert (
            tuple(lens.tokens()) == ids == tuple(app.field.codes.decode(raw_signal).ids)
        )
        assert (
            app.field.codes.encode(ids) == raw_signal
            and spelling["alphabet"] == app.field.codes.CODE
        )
    else:
        assert spelling["tokens"] is None and "field" not in spelling
    if camera == "scan":
        key = plane.terminal(plane.project(work, unknown=lens.holes))
        assert tuple(None if t == plane.UNKNOWN else t for t in key) == lens.cells
    return dict(
        **common,
        marks=len(work),
        answer=lens.text,
        complete=True,
        unresolved=len(lens.holes),
        start=i,
        end=j,
        original=item["source"]["fingerprint"],
        projected=item["answer"]["fingerprint"],
    )


def verify(pin):
    report = c.read(e.OUT, pin)
    b = report["bindings"]
    assert report["complete"] and b == e.binding(b["release"])
    rows = list(c.consume(e.LEDGER, report["rows"]))
    cases, q = e.addresses()
    assert report["runs"] == len(rows) == 320 and report["questions"] == len(q) == 160
    out = []
    for i, (address, raw) in enumerate(zip(e.request(cases), rows, strict=True)):
        assert raw["ordinal"] == i and raw["request"] == address and raw["seconds"] > 0
        output = recover(
            e.REPORTS / str(i),
            s.img(address["source"]),
            q[address["index"]],
            b["model"],
            raw["report"],
        )
        out.append(dict(address, ordinal=i, seconds=raw["seconds"], **output))
        if (i + 1) % 80 == 0:
            print("read back", i + 1, flush=True)
    assert sum(e.usage(e.REPORTS / str(j)) for j in range(len(rows))) == report["bytes"]
    return out


def main(pin):
    os.umask(0o077)
    cg, t = cap.setup((OUT, ANSWERS), cpu=True)
    rows = verify(pin)
    h = c.rows(ANSWERS, rows)
    assert rows == list(c.consume(ANSWERS, h))
    cost = cap.cpu_cost(cg, t)
    assert cost["seconds"] <= 2700
    print(
        "checked",
        c.save(
            OUT,
            dict(
                source=pin,
                rows=h,
                code=c.sha(__file__),
                runs=len(rows),
                cameras=dict(Counter(r["camera"] for r in rows)),
                page_marks=sum(r["page_marks"] for r in rows),
                reply_marks=sum(r["marks"] for r in rows),
                unresolved=sum(r["unresolved"] for r in rows),
                complete=True,
                cost=cost,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
