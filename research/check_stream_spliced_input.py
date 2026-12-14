"""Deliver the original chosen rectangles to the real question boundary with no name."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter
import sys
from PIL import Image
from radial import (
    stream_written_desk as desk,
    stream_canvas_desk as chunks,
    stream_sign_layout as latest,
)
from radial.stream_folio import Glyph, png
from radial.stream_selection_base import lexicon
from radial.stream_one_sign import original
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_exchange import dumps, loads
from research import reserve_stream_sign_layout as reference
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows

sign = reference.sign
PUB = Path("evidence/stream-v1/page-encoder/writing/browser/input")
OUT = PUB / "capture.json"
DATA = sign.HERE / "capture-spliced.jsonl.gz"
PROTOCOL = "8244c350980f6de8e45325ccec1224095acbd5a80aa7a4edf00b3f1de4247b11"
CODE = (
    "radial/stream_selection_base.py",
    "radial/stream_canvas_desk.py",
    "radial/stream_spliced_input.py",
    "radial/stream_written_page.py",
    "radial/stream_written_desk.py",
    "radial/stream_auto_input.py",
    "radial/stream_sign_layout.py",
    "radial/stream_folio.py",
    "radial/glyph_input.py",
    "radial/see_glyphs.py",
    "radial/write_glyphs.py",
    "research/check_stream_spliced_input.py",
)


def photo(raw, nb):
    output = nb.request(dict(op="written", step="photo", kind="photo", file=chunks.data(raw)))
    body = output["page"]
    page = validate(body)
    meta = output["capture"]
    assert meta["source"] == sign.h(raw) and len(meta["boxes"]) == len(page)
    independent = nb.splicer.layer.inspect(raw)
    assert independent.visual == page
    assert all(independent.index[0][key] == val for key, val in meta.items())
    with Image.open(BytesIO(raw)) as r:
        w, h = r.size
    full = Glyph.from_image(original(raw))
    assert not meta["mode"] == "whole" or full == page.cells[0]
    return (
        body,
        page,
        dict(
            meta=meta,
            full=full.digest,
            full_box=(0, 0, w, h),
            kept_whole=(len(page) == 1 and page.cells[0] == full),
            cells=len(page),
            chosen=[g.digest for g in page.cells],
        ),
    )


def validate(row):
    seq = chunks.receive(row["frames"])
    assert row["surface"] == seq.fingerprint
    for g, raw in zip(seq.cells, row["cells"], strict=True):
        assert g == Glyph.from_image(original(chunks.raw(raw))) == g.anonymous()
    return seq


def mixed(kind, texts, pictures, nb):
    fields = []
    cells = []
    actual = []
    for i, word in enumerate(texts):
        fields.append(word)
        if word:
            field = nb.splicer.text(word, kind)
            cells.extend(field.strip_labels().cells)
        if i < len(pictures):
            body, expected, meta = pictures[i]
            fields.append(body["frames"])
            start = len(cells)
            cells.extend(expected.cells)
            actual.append((start, len(cells)))
    reply = nb.request(dict(op="written", step="weave", kind=kind, fields=fields))
    page = validate(reply["page"])
    assert reply["spans"][1::2] == actual and page.cells == tuple(cells)
    entry = desk.app.media(chunks.receive(reply["page"]["frames"]), None, nb.joint)
    assert tuple(z for z in entry.positions if isinstance(z, Glyph)) == page.cells
    html = sheet(page)
    wire = dumps(nb.joint.encode(page))
    assert unpack(html) == page == nb.joint.read(loads(wire, nb.joint)).cells.strip_labels()
    return dict(
        kind=kind,
        cells=len(page),
        visual=page.fingerprint,
        html=sign.h(html),
        eqg=sign.h(wire),
        spans=reply["spans"],
        parts=[v[2] for v in pictures],
    )


def inspect(group, idx, raws, words, nb):
    shots = []
    issues = []
    for raw in raws:
        try:
            shots.append(photo(raw, nb))
        except (ValueError, RuntimeError, OSError) as e:
            issues.append(dict(source=sign.h(raw), error=type(e).__name__, why=str(e)[:160]))
    analyses = []
    if not issues:
        for route in ["type", "shape"]:
            try:
                analyses.append(mixed(route, words, shots, nb))
            except (ValueError, RuntimeError, OSError) as e:
                issues.append(dict(type=route, error=type(e).__name__, why=str(e)[:160]))
    return dict(
        group=group,
        index=idx,
        sources=list(map(sign.h, raws)),
        confirmed=not issues,
        analysis=analyses,
        issues=issues,
    )


def summary(rows):
    result = {}
    for r in rows:
        counts = result.setdefault(r["group"], Counter())
        counts["turns"] += 1
        counts["verified"] += int(r["confirmed"])
        if r["analysis"]:
            shots = r["analysis"][0]["parts"]
            counts["photos"] += len(shots)
            for shot in shots:
                counts["exact_photos"] += int(shot["kept_whole"])
                counts["whole"] += int(shot["meta"]["mode"] == "whole")
                counts["cells"] += shot["cells"]
                counts["two"] += int(shot["cells"] == 2)
    return result


def main(pin, eye):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and pin == PROTOCOL == sha(PUB / "design.md")
    assert eye == latest.DECISION == sha(reference.PUB / "result.json")
    assert not OUT.exists() and not DATA.exists()
    code = {p: sha(p) for p in CODE}
    sign.sources()
    _, joint = lexicon()
    nb = desk.Notebook(joint)
    rows = []
    for idx, a, b in islice(sign.illustrated(), 8):
        for key, inputs, words in [
            ("one", [a], ["这个字", "是怎样演变的？"]),
            ("two", [a, b], ["How did ", " change into ", "?"]),
            ("joined", [sign.joint(a, b)], ["这两种写法", "有什么联系？"]),
        ]:
            rows.append(inspect(key, idx, list(map(png, inputs)), words, nb))
    for k, source in [
        ("paragraph", sign.paragraphs()),
        ("book", (r for _, r in reference.book.pictures(reference.BOOK))),
    ]:
        for i, raw in enumerate(islice(source, 4)):
            rows.append(inspect(k, i, [raw], ["阅读", "后用英文概括。"], nb))
    assert len(rows) == 32
    result = summary(rows)
    assert code == {p: sha(p) for p in CODE}
    assert all(len(row["analysis"]) == 2 or row["issues"] for row in rows)
    digest = save_rows(DATA, rows)
    run = receipt(cg, t)
    assert not run["swap_bytes"] and run["seconds"] < 1800
    camera = read(reference.PUB / "result.json")
    write(
        OUT,
        dict(
            protocol=pin,
            release=eye,
            camera=camera["camera"],
            automatic=camera["eligible"],
            code=code,
            cases=len(rows),
            both_styles=sum(r["confirmed"] for r in rows),
            stats=result,
            failures=[
                dict(group=r["group"], index=r["index"], issues=r["issues"]) for r in rows if r["issues"]
            ],
            rows=digest,
            cost=run,
        ),
    )
    print(sha(OUT), result, run, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
