"""Select an original span from an English or Chinese notice.

Coordinates and pictures come from the observation. The clean visual
projection is used only for the optional spelling. The support head can
veto the entire envelope. It never supplies replacement words.
"""

from time import perf_counter
from math import isfinite
from io import BytesIO

from PIL import Image
import torch

from radial.stream_folio import Folio, png
from radial.ilm.tokens import Pieces, lexicon
from equisymbol import leaf, paired_support as ps, quote_or_silence as base
from equisymbol.alphabet_attention import Pictured
from equisymbol.visual_dialogue import print_run
from equisymbol.visible_reply import Carrier
from . import placed, pages, runtime

RELEASE = "3578379d10fd2410b9077890be4e7f78289178c789126b4fc508fbdeeeaeb063"
LIMIT = 960


def value(raw, limit=LIMIT):
    raw = placed.image(raw)
    if isinstance(raw, str):
        if not raw.strip() or len(raw) >= limit:
            raise ValueError("Use a short nonempty passage and question")
        return "text", raw
    if isinstance(raw, list):
        return "tokens", Pieces.native(raw)
    if isinstance(raw, bytes):
        if len(raw) > leaf.MAXIMUM or raw.startswith(b"%PDF-"):
            raise ValueError("Supply a short passage or an image")
        if raw.startswith(pages.MAGIC):
            marks = Carrier.receive(lexicon(), raw).ink
            if not 0 < len(marks) < limit:
                raise ValueError("Choose a shorter stream")
            return "glyphs", marks
        # Validate dimensions and format before invoking the reading camera.
        with Image.open(BytesIO(raw)) as im:
            if im.width * im.height > 16_777_216 or im.format not in (
                "PNG",
                "JPEG",
                "WEBP",
            ):
                raise ValueError("Use a picture no larger than 16 megapixels")
        return "image", raw
    if isinstance(raw, Image.Image):
        if raw.width * raw.height > 16_777_216:
            raise ValueError("Use a picture no larger than 16 megapixels")
        return "image", raw
    raise ValueError("Use text, token IDs, a glyph stream or a picture")


def framed(tape):
    """Visible rulers fix the reading order even after PNG metadata is lost."""
    w = max(g.width for g in tape.cells) + 4
    h = max(g.height for g in tape.cells) + 4
    n = len(tape)
    widths = (
        k
        for k in range(1, min(n, 256) + 1)
        if 5 + k * w <= 16384
        and 5 + ((n + k - 1) // k) * h <= 16384
        and (5 + k * w) * (5 + ((n + k - 1) // k) * h) <= 16_777_216
    )
    columns = min(widths, key=lambda k: abs(k * w - 1080), default=None)
    if columns is None:
        raise ValueError("Choose a smaller passage")
    page = tape.framed(columns)
    if len(page) > leaf.MAXIMUM or Folio.read(page) != tape:
        raise ValueError("This image cannot be reopened at the same scale")
    boxes = []
    for i, g in enumerate(tape.cells):
        x, y = 6 + (i % columns) * w, 6 + (i // columns) * h
        boxes.append([x, y, x + g.width, y + g.height])
    return page, boxes


def bundle(files, stem, tape, original=None, boxes=None):
    wire = Carrier.make(lexicon(), tape)
    if boxes is None:
        plate, boxes = framed(tape)
    else:
        plate = png(original)
    runtime.verify(wire.payload, plate, boxes, tape)
    files[stem + ".png"] = plate
    files[stem + ".eqg"] = wire.payload
    return [list(map(int, b)) for b in boxes]


def gate(decision):
    if decision is None:
        return None
    if (
        not all(map(isfinite, [decision.value, decision.cutoff]))
        or decision.accepted != (decision.value >= decision.cutoff)
        or decision.accepted != (decision.answer is not None)
        or decision.language not in (0, 1)
    ):
        raise ArithmeticError("Inconsistent support decision")
    return dict(
        accepted=decision.accepted,
        score=decision.value,
        cutoff=decision.cutoff,
        group=decision.language,
    )


def pack(reply, forms, query, mode, test, stamp, *, span=None):
    checking = gate(test)
    if (mode == "passage") != (span is not None):
        raise ArithmeticError("Missing or unexpected whole-page decision")
    if (mode == "screen") != (checking is not None) or mode not in (
        "screen",
        "quote",
        "passage",
    ):
        raise ArithmeticError("Incorrect extract policy")
    meta = dict(
        format="EquiSymbol/Notice/1",
        mode=mode,
        task=mode,
        model=stamp,
        forms=forms,
        decision=checking,
    )
    if test is not None and not test.accepted:
        # No locations, preview, cached user material or text survive a veto.
        return runtime.Envelope(
            dict(
                **meta, length=0, complete=False, stop="withheld", copy=None, sha256={}
            ),
            {},
        )
    field, a, b = reply.field, int(reply.left), int(reply.right)
    fits = (
        len(field) + len(query) <= LIMIT
        if span is None
        else len(field) <= 4096 and len(query) <= 256
    )
    if not 0 <= a < b <= len(field) or not fits or b - a > 96:
        raise ArithmeticError("Invalid returned extent")
    original = field.stream(0, len(field))
    if original.cells[a:b] != reply.evidence.cells:
        raise ArithmeticError("Edited marks cannot serve as the quotation")
    files = {}
    region = field.region(0, len(field))
    boxes = bundle(files, "source", original, field.original, region)
    qboxes = bundle(files, "question", query)
    answer = bundle(files, "answer", reply.evidence)
    with Image.open(BytesIO(files["source.png"])) as im:
        files["source-marked.png"] = png(leaf.marked(im, boxes[a:b]))
    left, right = max(a - 32, 0), min(len(field), b + 32)
    sample, rects = print_run.proof(Folio(original.cells[left:right]))
    files["excerpt.png"] = png(leaf.marked(sample, rects[a - left : b - left]))
    if span is not None:
        meta["attention"] = span
        # The transcription may substitute a known glyph for a source crop.
        # Keep those two visual streams independently retrievable.
        meta["projection"] = bundle(files, "reading", reply.visual)
    name = reply.spelling().text
    if sum(map(len, files.values())) > 44 << 20:
        raise ValueError("Choose a smaller page")
    row = dict(
        **meta,
        length=b - a,
        complete=True,
        stop="interval",
        copy=name,
        marks=len(field),
        positions=answer,
        fields=dict(source=boxes, question=qboxes),
        boxes=boxes[a:b],
        location=dict(answer=[a, b], quotation=[left, right]),
        sha256={key: pages.sha(v) for key, v in files.items()},
    )
    return runtime.Envelope(row, files)


class Reader:
    def __init__(self, current, *, checked=False):
        self.checker = current if checked else None
        self.model = current.model if checked else current

    @classmethod
    def load(cls, path=ps.DEFAULT, *, pin=None):
        if pin is not None:
            item = cls(ps.Reader.load(path, sha256=pin), checked=True)
            item.pin = pin
            return item
        return cls(
            base.System.load(base.DEEP, base.READER, device="cpu", capture=False)
        )

    @torch.inference_mode()
    def __call__(self, page, question, *, mode="quote"):
        start = perf_counter()
        if mode not in ("screen", "quote") or (
            mode == "screen" and self.checker is None
        ):
            raise ValueError("Requested policy is unavailable")
        sf, p = value(page)
        qf, q = value(question)
        query = self.model.model.prepare(q).working.visual
        if not 0 < len(query) < LIMIT:
            raise ValueError("Expected 1 to 959 question marks")
        setup = perf_counter()
        test = None
        stamp = dict(reader=base.READER)
        prompt = Pictured(query)
        if mode == "screen":
            stamp["release"] = self.pin
            test = self.checker.read(prompt, p)
            reply = test.answer
        else:
            reply = self.model.read(prompt, p)
            if self.checker is not None:
                self.model.attention.take()
        issued = perf_counter()
        result = pack(reply, dict(source=sf, question=qf), query, mode, test, stamp)
        result.record["seconds"] = dict(
            prepare=setup - start, read=issued - setup, proof=perf_counter() - issued
        )
        return result
