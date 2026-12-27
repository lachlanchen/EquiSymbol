"""Visual questions and visible alternatives through the same loaded weights.

Represent each input field by a string, a native token sequence, the bytes
of its EQG tape or a PIL image. A single image is a complete form. Separated
fields may mix modalities. No answer key, file name or precomputed answer
enters the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import png

from equisymbol.branches import exchange, forms, network, optics, runtime, sheet
from equisymbol.ink_span import camera
from equisymbol.ink_span.surface import Surface
from equisymbol.united import Reader, layout
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run

MAXIMUM = 8 << 20


def photo(blob):
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAXIMUM:
        raise ValueError("Invalid image size")
    with Image.open(BytesIO(blob)) as raw:
        if (
            raw.format not in {"PNG", "JPEG", "WEBP"}
            or getattr(raw, "n_frames", 1) != 1
            or max(raw.size) > 8192
            or raw.width * raw.height > 8000000
        ):
            raise ValueError(
                "Use a single JPG, PNG or WebP of at most eight million pixels"
            )
        return ImageOps.exif_transpose(raw).copy()


def surface(value, fixed):
    if isinstance(value, Image.Image):
        if max(value.size) > 8192 or value.width * value.height > 8000000:
            raise ValueError("Choose a smaller page")
        return Surface(value, value.width != 1024 or value.height % 32 != 0)
    if isinstance(value, bytes):
        if len(value) > MAXIMUM:
            raise ValueError("Use a shorter tape")
        return Surface.glyphs(value)
    return Surface.typed(sheet.read(value), fixed)


def stream(picture, boxes):
    if (
        len(boxes) > 8192
        or sum((r - left) * (b - t) for left, t, r, b in boxes) > 8000000
    ):
        raise ValueError("Use fewer marks")
    return Carrier.make(lexicon(), optics.boxes_image(picture, boxes)).payload


def marked(page, boxes):
    image = page.convert("RGB")
    pen = ImageDraw.Draw(image, "RGBA")
    for x, y, r, b in boxes:
        pen.rectangle((x, y, r - 1, b - 1), fill=(245, 183, 61, 62))
        pen.line((x, b - 1, r - 1, b - 1), fill=(182, 66, 28, 240), width=2)
    return image


def check_answer(page, boxes, answer, eqg, places):
    """Independently invert the two files and compare with original rectangles."""
    ink = optics.boxes_image(page, boxes)
    actual = Carrier.receive(lexicon(), eqg).ink
    with Image.open(BytesIO(answer)) as im:
        other = print_run.recover(im, places)
    if actual != ink or other != ink:
        raise ArithmeticError("The answer would not replay at these addresses")


@dataclass(frozen=True)
class Result:
    report: dict
    files: dict[str, bytes]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, raw in self.files.items():
            with (directory / name).open("xb") as output:
                output.write(raw)


def finish(report, files, stamp, tic):
    if sum(map(len, files.values())) > 44 << 20:
        raise ValueError("Return images too large. Supply a shorter passage")
    result = dict(
        report,
        model=stamp,
        hashes={k: sha256(v).hexdigest() for k, v in files.items()},
        ms=round((perf_counter() - tic) * 1000, 2),
    )
    wire = (
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    return Result(json.loads(wire), files | {"reading.json": wire})


def joined(model, fields):
    """Pack independent photographs at their original resolution.

    Sites are detected on each photograph at its own pitch. Padding the
    display between fields cannot add a token or change an attention key.
    """
    width = max(page.picture.width for page in fields)
    height = sum(page.picture.height for page in fields) + (len(fields) - 1) * 32
    if height > 16384 or width * height > 8000000:
        raise ValueError("Use a shorter form")
    proof = Image.new("L", (width, height), 255)
    positions = []
    vectors = []
    cells = []
    top = 0
    for field in fields:
        gray = camera.gray(field.picture)
        rect, query = camera.geometry(model.optical, gray, field.adaptive)
        if not rect or query is None:
            raise optics.Unreadable("lost_field")
        if len(rect) > 512:
            raise optics.Unreadable("overflow")
        if field.adaptive:
            from equisymbol.camera_intervals import source_cuts

            rect = source_cuts(gray, rect)
        proof.paste(gray, (0, top))
        cells.append(
            tuple((int(x), int(y) + top, int(r), int(b) + top) for x, y, r, b in rect)
        )
        positions.append((top, top + gray.height))
        top += gray.height + 32
        vectors.append(query)
    widths = tuple(map(len, cells))
    if max(widths[1:]) > 128 or sum(widths) + 3 + 2 * (len(fields) - 2) > 512:
        raise optics.Unreadable("overflow")
    return proof, optics.Scan(
        tuple(positions), tuple(cells), widths, torch.cat(vectors)
    )


class Desk:
    def __init__(self, reader, stamp, fast=None):
        if reader.model is not reader.choices.model:
            raise ValueError("Use a single model for both answer spaces")
        if fast is not None and fast.net is not reader.model:
            raise ValueError("Wrong accelerated state")
        self.reader = reader
        self.stamp = stamp
        self.fast = fast
        self.adaptive = None
        if stamp.get("source_cuts"):
            from equisymbol.camera_intervals import Model

            self.adaptive = Model(reader.model.optical, reader.model.language).eval()

    def quote(self, p, q, tic):
        first = p.picture
        ask = q.picture if q else None
        modes = p.adaptive, q.adaptive if q else False
        trace = {"route": "ordinary"}
        if self.fast is not None and q is None and not p.adaptive:
            rec, trace = self.fast.read_details(first)
        elif self.adaptive is not None and any(modes):
            rec = self.adaptive.read(first, ask, auto=modes)
            trace = {"route": "original_photo"}
        else:
            rec = self.reader.model.read(first, ask, auto=modes)
        data = rec.record()
        chosen = rec.passage[slice(*rec.span)] if rec.span else []
        files = {"source.png": png(first)}
        if q:
            files["question.png"] = png(ask)
        if rec.passage:
            files["source.eqg"] = stream(first, rec.passage)
        if rec.question:
            files["question.eqg"] = stream(ask if q else first, rec.question)
        if rec.status == "complete":
            check_answer(first, chosen, rec.png, rec.eqg, rec.places)
            files.update(
                {
                    "selection.png": png(marked(first, chosen)),
                    "answer.png": rec.png,
                    "answer.eqg": rec.eqg,
                }
            )
        return finish(
            dict(
                task="quote",
                status=rec.status,
                boxes=chosen,
                execution=trace,
                marks=len(rec.passage),
                adaptive=modes,
                decision=data,
            ),
            files,
            self.stamp,
            tic,
        )

    def choose(self, page, scan, tic, *, adaptive=False, packed=False):
        eye = self.reader.model.optical
        language = self.reader.model.language
        vectors = optics.project(eye, language, scan.vectors)
        plan = network.plan([scan.widths], "full")
        scores = network.score(language, vectors, plan)[0].cpu()
        output = runtime.outcome(page, scan, scores, plan.work)
        rec = output.record
        chosen = rec["source_boxes"]
        check_answer(page, chosen, output.image, output.payload, rec["answer_boxes"])
        files = {
            "source.png": png(page),
            "selection.png": png(marked(page, chosen)),
            "answer.png": output.image,
            "answer.eqg": output.payload,
        }
        for i, boxes in enumerate(scan.cells):
            name = ("source", "question")[i] if i < 2 else f"choice-{i-1}"
            files[name + ".eqg"] = stream(page, boxes)
        # A full sheet can be reconstructed only if all of its ink was cut.
        # Mixed scale fields are separately addressable by their original tapes.
        if not packed:
            try:
                whole = exchange.transmit(page, scan)
            except ValueError:
                whole = None
            if whole is not None:
                files["sheet.eqs"] = sheet.pack(whole, adaptive)
        return finish(
            dict(
                task="choose",
                status=rec["stop"],
                ordinal=rec["choice"] + 1,
                boxes=chosen,
                marks=scan.widths[0],
                decision=rec,
                adaptive=adaptive,
                packed=packed,
                sheet="sheet.eqs" in files,
            ),
            files,
            self.stamp,
            tic,
        )

    @torch.inference_mode()
    def read(self, passage, question=None, choices=(), *, fixed=False):
        """Question and alternatives are optional on a complete pictured form."""
        tic = perf_counter()
        if not isinstance(fixed, bool):
            raise ValueError("Invalid type style")
        if not isinstance(choices, (tuple, list)) or len(choices) not in (
            0,
            2,
            3,
            4,
            5,
            6,
        ):
            raise ValueError("Use two to six alternatives or none")
        net = self.reader.model
        try:
            if question is None:
                if choices:
                    raise ValueError("Provide a question")
                if isinstance(passage, bytes) and passage[:4] == b"EQS1":
                    page, adapt = sheet.reopen(passage)
                    p = Surface(page, adapt)
                elif isinstance(passage, Image.Image):
                    p = surface(passage, fixed)
                else:
                    raise ValueError(
                        "Type a question or supply a complete photographed form"
                    )
                gray = camera.gray(p.picture)
                if p.adaptive:
                    try:
                        visual = exchange.fine_scan(net.optical, gray)
                    except optics.Unreadable as err:
                        if str(err) == "layout":
                            return self.quote(p, None, tic)
                        raise
                else:
                    if layout(gray) == "interval":
                        return self.quote(p, None, tic)
                    visual = optics.read_scan(net.optical, gray)
                return self.choose(gray, visual, tic, adaptive=p.adaptive)
            if not choices:
                return self.quote(
                    surface(passage, fixed), surface(question, fixed), tic
                )
            raw = [passage, question, *choices]
            if all(isinstance(x, (str, list)) for x in raw):
                page, _ = forms.print_page([sheet.read(x) for x in raw], int(not fixed))
                visual = optics.read_scan(net.optical, page)
                return self.choose(page, visual, tic)
            page, visual = joined(net, [surface(x, fixed) for x in raw])
            return self.choose(page, visual, tic, packed=True)
        except optics.Unreadable as problem:
            return finish(
                dict(task="layout", status=str(problem), boxes=[], marks=0),
                {},
                self.stamp,
                tic,
            )


def restore(device="cpu", *, study=False, state_dir=None, execution="ordinary"):
    from .release import endpoints, executor

    cfg, eye, language = endpoints(state_dir, study)
    reader = Reader.restore(eye, cfg["eye"], language, cfg["reader"], device)
    cfg["source_cuts"] = bool(study)
    fast = executor(reader.model, cfg, execution)
    return Desk(reader, cfg, fast)
