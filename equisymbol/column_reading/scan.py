"""Use the same learned eye on every region. Carry the location of each cut."""

from dataclasses import dataclass
from hashlib import sha256
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio
from .partition import camera_image, inspect


@dataclass
class Scan:
    reading: object
    cuts: list
    layout: dict


def check(eye, image):
    page = eye.read(image)
    verify(image, page, page.record["cuts"])
    return page


def verify(image, page, cuts):
    original = PairedStrip.loads(page.eqr).original.cells
    width, height = image.size
    for m, box in zip(original, cuts, strict=True):
        if box is None:
            continue
        x, y, r, b = box[:4]
        if not (
            0 <= x < r <= width
            and 0 <= y < b <= height
            and (m.width, m.height) == (r - x, b - y)
        ):
            raise ValueError("Glyph outside the picture")
        if image.crop((x, y, r, b)).convert("RGBA").tobytes() != m.rgba:
            raise ValueError("Unexpected change in the photographed strokes")


def scan(eye, image, arrange=True):
    upright = camera_image(image)
    plan = inspect(upright) if arrange else None
    layout = {} if not plan else plan.as_dict()
    layout.update(ordered=bool(plan and len(plan.regions) > 1), size=list(upright.size))
    if not layout["ordered"]:
        record = check(eye, upright)
        return Scan(record, [r[:4] for r in record.record["cuts"]], layout)
    space = eye.read("x x")
    separator = PairedStrip.loads(space.eqr).select(1, 2)
    if space.text != "x x":
        raise ValueError("The camera does not preserve spaces")
    pictures, labels, cuts = [], [], []
    inventory = []
    for region in plan.regions:
        if pictures:
            pictures.extend(separator.original.cells)
            labels.extend(separator.reading.cells)
            cuts.append(None)
        x, y, _, _ = region.box
        part = check(eye, upright.crop(region.box))
        opened = PairedStrip.loads(part.eqr)
        start = len(cuts)
        pictures.extend(opened.original.cells)
        labels.extend(opened.reading.cells)
        for a, b, c, d, *_ in part.record["cuts"]:
            cuts.append([a + x, b + y, c + x, d + y])
        inventory.append(
            dict(
                role=region.role,
                begin=start,
                end=len(cuts),
                sha=sha256(part.eqr).hexdigest(),
            )
        )
    joint = PairedStrip(Folio(tuple(pictures)), Folio(tuple(labels)))
    joined = eye.read(joint.eqr)
    if joint != PairedStrip.loads(joined.eqr):
        raise ValueError("The reader changed the arranged picture")
    layout["parts"] = inventory
    verify(upright, joined, cuts)
    return Scan(joined, cuts, layout)


def centers(cuts):
    return [None if x is None else [(x[0] + x[2]) / 2, (x[1] + x[3]) / 2] for x in cuts]
