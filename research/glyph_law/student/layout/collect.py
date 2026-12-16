"""Read and answer complete printed requests. No translation references here."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import PIL
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
import torch

from equisymbol import layout
from equisymbol.model import Model
from equisymbol.vision import PREDICT
from radial import stream_written_log as record
from radial.ilm import small_pen
from radial.ilm.tokens import Pieces, vocabulary
from radial.ilm.paper import photo
from radial.stream_folio import Glyph, png
from research.glyph_law.student.browser import verification as check
from research.stream_exam_kit import save_rows
from research.stream_legend import read, write, sha

ENGINE = check.emit.engine
PUBLIC = ENGINE.PUBLIC / "layout"
LOCAL = ENGINE.LOCAL / "layout"
LEDGER = LOCAL / "answers.jsonl.gz"
FREEZE = PUBLIC / "freeze.json"
PROTOCOL = "e77b323fa96a96dca97bd1855741580a3f42713ee80384de7850c0c798f4e85e"
FACES = {
    "Sans": "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    "Serif": "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77",
}
CAP = 192
ROUTES = ("typed", "native", "frame")
VIEWS = ("flat", "lines", "cuts")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def decode(payload):
    return base64.b64decode(payload.encode("ascii"), validate=True)


def bindings():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL or sha(PREDICT[0]) != PREDICT[1]:
        raise ValueError("Changed detector or registration")
    return {
        name: sha(name)
        for name in (
            "equisymbol/layout.py",
            "equisymbol/lines.py",
            "equisymbol/vision.py",
            "equisymbol/model.py",
            "radial/stream_written_log.py",
            "research/glyph_law/student/browser/verification.py",
            "research/glyph_law/student/layout/collect.py",
            "research/glyph_law/student/layout/score.py",
        )
    }


def enrollment(arm, extra, decision):
    file = ENGINE.PUBLIC / "decision.json"
    if not decision or sha(file) != decision:
        raise ValueError("Complete and authenticate the compact comparison first")
    item = read(file)["training"]["guided"]
    assert item["sha256"] == arm and check.CAP == CAP
    card = small_pen._receipt("guided", arm, small_pen.model.ROOT)
    assert card["weights"] == item["source"]
    return check.request_list(arm, extra), card


def typefaces():
    for name, pin in FACES.items():
        file = Path("/usr/share/fonts/opentype/noto") / f"Noto{name}CJK-Regular.ttc"
        if sha(file) != pin:
            raise ValueError("Different font", name)
        with TTFont(str(file), fontNumber=2, lazy=True) as data:
            codes = frozenset(data.getBestCmap())
        face = ImageFont.truetype(str(file), 32, index=2)
        assert "CJK SC" in face.getname()[0] and face.getname()[1] == "Regular"
        yield name, (face, codes)


def print_page(prompt, face, codes):
    """Single-page rendering. Respect explicit breaks and all native advances."""
    lines = prompt.split("\n")
    boxes = [face.getbbox(s, anchor="ls") for s in lines]
    ascent, descent = face.getmetrics()
    left = min(0, min(b[0] for b in boxes))
    top = min(-ascent, min(b[1] for b in boxes))
    right = max(max(b[2] for b in boxes), max(round(face.getlength(t)) for t in lines))
    bottom = max(descent, max(b[3] for b in boxes))
    width = right - left + 32
    pitch = bottom - top + 12
    im = Image.new("L", (width, pitch * len(lines) + 20), 255)
    draw = ImageDraw.Draw(im)
    for j, content in enumerate(lines):
        draw.text((16 - left, 16 - top + j * pitch), content, fill=0, font=face, anchor="ls")
    return png(im), sum(ord(ch) not in codes for ch in prompt if ch != "\n")


def input_controls(layer, prompt):
    page = layer.prepare(prompt)
    frame = page.working.visual.framed()
    tokens = Pieces.native(vocabulary().encode(prompt))
    assert tokens.text == prompt
    return dict(typed=page, native=layer.prepare(tokens), frame=layer.prepare(frame)), frame


def observations(reading, image):
    records = reading.original.doc.index
    meta = []
    for obj in records:
        for i, box, original in zip(
            range(obj["start"], obj["stop"]), obj["boxes"], obj["origins"], strict=True
        ):
            hit = reading.hits[i]
            assert i == original and Glyph.from_image(image.crop(box)) == reading.original.cells[i]
            meta.append(
                dict(
                    rect=list(box),
                    row=int(obj["line"]),
                    source=i,
                    slot=(None if hit.slot is None else int(hit.slot)),
                    local=None if hit.local is None else int(hit.local),
                    uncertain=bool(hit.uncertain),
                )
            )
    assert len(meta) == len(reading.hits)
    return meta


class Observed:
    """Passive capture below the public call, before serialization or readout."""

    def __init__(self, writer):
        self._writer = writer
        self.last = None

    def __getattr__(self, name):
        return getattr(self._writer, name)

    def write(self, page, **options):
        assert self.last is None
        answer = self._writer.write(page, **options)
        self.last = page, answer
        return answer


def respond(writer, observer, scene):
    assert observer.last is None
    t0 = perf_counter()
    try:
        response = writer(scene, pictures_only=True, maximum=CAP, cache=True)
    except ValueError as exc:
        observer.last = None
        return dict(failure=str(exc), seconds=perf_counter() - t0)
    duration = perf_counter() - t0
    page, answer = observer.last
    observer.last = None
    assert page == record.Page.query(scene.working.visual)
    assert response.visual == answer.cells.strip_labels() and response.reply.stop == answer.stop
    assert response.reply.trace["events"] == answer.trace()
    for part in response.citations:
        if part.position is not None:
            assert part.observed == scene.original.cells[part.position]
    return dict(
        input=encode(scene.working.visual.framed()), seconds=duration, reply=record.write(page, answer)
    )


def printed(writer, observer, payload, missing):
    start = perf_counter()
    base = dict(raster=encode(payload), sha256=digest(payload), missing=missing)
    try:
        reading = writer.layer.observe(payload)
    except ValueError as exc:
        return dict(base, failure=str(exc), seconds=perf_counter() - start)
    cost = perf_counter() - start
    meta = observations(reading, photo(payload))
    views = {}
    for name in VIEWS:
        scene = layout.paragraph(reading, view=name)
        views[name] = respond(writer, observer, scene)
    return dict(base, seconds=cost, detector=meta, views=views)


def collect(writer, observer, req, faces):
    i, corpus, lang, case, original, _ = req
    controls, frame = input_controls(writer.layer, case["prompt"])
    assert record.Page.query(controls["typed"].working.visual) == original
    routes = {k: respond(writer, observer, v) for k, v in controls.items()}
    scans = {}
    for name, face in faces.items():
        payload, missing = print_page(case["prompt"], *face)
        scans[name] = printed(writer, observer, payload, missing)
    return dict(
        index=i,
        corpus=corpus,
        language=lang,
        id=case["id"],
        frame=digest(frame),
        controls=routes,
        prints=scans,
    )


def run(arm, extra, decision):
    started = perf_counter()
    torch.set_num_threads(1)
    root = check.emit.src.bounds(8, False)
    torch.use_deterministic_algorithms(True)
    files = bindings()
    if any(f.exists() for f in (LEDGER, FREEZE)):
        raise FileExistsError(LEDGER)
    req, card = enrollment(arm, extra, decision)
    faces = dict(typefaces())
    before = perf_counter()
    writer = Model.load(
        ENGINE.LOCAL / "guided" / "writer.safetensors", card["weights"], layer=layout.LineInput()
    )
    observer = Observed(writer.writer.writer)
    writer.writer.writer = observer
    restore = perf_counter() - before

    def emit():
        for case in req:
            row = collect(writer, observer, case, faces)
            print("answered", row["index"], round(perf_counter() - started, 2), flush=True)
            yield row

    fingerprint = save_rows(LEDGER, emit())
    assert files == bindings()
    write(
        FREEZE,
        dict(
            protocol=PROTOCOL,
            training=arm,
            additional=extra,
            decision=decision,
            model=card["weights"],
            detector=PREDICT[1],
            faces=FACES,
            source=files,
            requests=len(req),
            ledger=fingerprint,
            cap=CAP,
            restore=restore,
            seconds=perf_counter() - started,
            pillow=PIL.__version__,
            torch=torch.__version__,
            peak=int((root / "memory.peak").read_text()),
            swap=int((root / "memory.swap.peak").read_text()),
        ),
    )
    print(sha(FREEZE), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
