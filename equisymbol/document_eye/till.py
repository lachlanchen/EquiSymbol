"""Read the five money fields of one photographed receipt.

The anonymous carrier comes first. Its optional readback does not
determine the location, repair a digit or balance a transaction.
"""

from io import BytesIO
from time import perf_counter
from PIL import Image, ImageOps
import torch

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, print_run, receipt_transfer as api
from radial.stream_folio import Folio, png
from . import placed, runtime, pages

MAX_PIXELS = 36_000_000
FIELDS = api.m.NAMES
FORMAT = "EquiSymbol/Amounts/1"


def available():
    return all(p.is_file() for p in api.parent().values())


def plane(value):
    if isinstance(value, placed.Source):
        if "page.bin" not in value.files:
            raise ValueError("Receipt needs positioned marks")
        pic = value.image
        if pic.width * pic.height > MAX_PIXELS:
            raise ValueError("Use a smaller page")
        return pic.convert("RGB"), "placed"
    if not isinstance(value, bytes) or not 0 < len(value) <= pages.MAX_FILE:
        raise ValueError("Use one photograph or a positioned page")
    try:
        with Image.open(BytesIO(value), formats=("PNG", "JPEG", "WEBP")) as photo:
            if (
                photo.width * photo.height > MAX_PIXELS
                or getattr(photo, "n_frames", 1) != 1
            ):
                raise ValueError("Use one picture up to 36 megapixels")
            upright = ImageOps.exif_transpose(photo)
            return upright.convert("RGB"), "image"
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Supply a readable PNG, JPEG or WebP") from error


def pack(model, page, kind, form, clock):
    """Preserve each answer exactly. Offsets partition the concatenated strips."""
    files = dict(form.packets)
    table = model.printer.table
    rows = []
    highlight = []
    tape = []
    values = []
    covered = []
    for label, f in zip(FIELDS, form.fields, strict=True):
        if label != f["name"]:
            raise ArithmeticError("Unexpected order")
        start = len(tape)
        if f["answer"]:
            a = Carrier.receive(table, files[f["answer"]])
            if a.corrections or "".join(a.characters) != f["value"]:
                raise ArithmeticError("Mismatched reading")
            tape.extend(a.ink.cells)
            files[label + ".png"] = png(print_run.proof(a.ink)[0])
        if f["witness"]:
            original = Carrier.receive(table, files[f["witness"]])
            coords = form.boxes[f["site"] - 1]
            im = original.ink.cells[0].original()
            if (
                original.corrections
                or len(original.ink) != 1
                or im.size != (coords[2] - coords[0], coords[3] - coords[1])
                or im.tobytes() != page.crop(tuple(coords)).convert("RGBA").tobytes()
            ):
                raise ArithmeticError("The ink changed in transit")
            files[label + "-source.png"] = png(im)
            highlight.append(coords)
        covered.append(f["status"] == "complete")
        values.append(f["value"] if covered[-1] else None)
        rows.append(
            dict(
                **f,
                range=[start, len(tape)],
                box=form.boxes[f["site"] - 1] if f["site"] else None,
            )
        )
    if tape:
        wire = Carrier.make(table, Folio(tuple(tape)))
        if wire.corrections:
            raise ArithmeticError("Corrupt answer")
        files["answer.eqg"] = wire.payload
        files["answer.png"] = png(print_run.proof(wire.ink)[0])
    files["source.png"] = png(runtime.overview(page, highlight, 900, 1440))
    if sum(map(len, files.values())) > 46 << 20:
        raise ValueError("Receipt output exceeds the file limit")
    partial = any(f["status"] == "incomplete" for f in rows)
    stop = "partial" if partial else "assigned" if any(covered) else "none"
    trace = form.as_dict()
    record = dict(
        format=FORMAT,
        mode="receipt",
        reader=model.condition,
        weights=model.pins,
        source=dict(kind=kind, size=list(page.size), rgb=ink.visual_hash(page)),
        site_boxes=trace["boxes"],
        paths=trace["paths"],
        scores=trace["scores"],
        fields=rows,
        values=dict(zip(FIELDS, values)),
        stop=stop,
        complete=stop == "assigned",
        length=len(tape),
        seconds=clock,
        sha256={k: pages.sha(v) for k, v in files.items()},
    )
    return runtime.Envelope(record, files)


class Reader:
    """One set of weights for all receipts. Check the displayed evidence."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, device="cpu"):
        model = api.prior.Reader.load(device=device, mode="outside", expected=api.PAST)
        return cls(model)

    @torch.inference_mode()
    def __call__(self, page):
        then = perf_counter()
        image, kind = plane(page)
        decoded = perf_counter()
        if self.model.compiled.device.type == "cuda":
            # Use the same precision as the single-reader release. The room
            # serializes requests. Restore the writer's setting on return.
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                form = self.model.page(image)
        else:
            form = self.model.page(image)
        read = perf_counter()
        result = pack(
            self.model,
            image,
            kind,
            form,
            dict(decode=decoded - then, read=read - decoded),
        )
        result.record["seconds"]["return"] = perf_counter() - read
        return result
