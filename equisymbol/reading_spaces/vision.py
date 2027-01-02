"""One camera pass with one or several choices for intervening paper."""

from dataclasses import dataclass
from hashlib import sha256
import torch
from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts import camera as c, marks
from . import gap

MODES = ("parts", "peak", "gaps")


@dataclass(frozen=True)
class Observed:
    picture: object
    box: tuple
    view: gap.View
    width: int
    n: int


def record(raw, net):
    page = c.picture(raw)
    regions, lines = c.resolve(page)
    readings = []
    for box, (patch, width, body) in zip(regions, lines, strict=True):
        v = net(torch.from_numpy(patch[None]))[0]
        readings.append(Observed(page, box, gap.analyze(body, width, v), width, len(v)))
    return readings


def draw(rows, rules, mode):
    bank = marks.palette()
    ids = []
    glyphs = []
    boxes = []
    regions = []
    records = []
    original = rows[0].picture
    for row in rows:
        path, cuts = rules.separate(row.view, mode)
        if ids:
            ids.append(gap.SPACE)
            glyphs.append(bank.glyphs[" "])
            boxes.append(None)
        if len(ids) + len(path) > 4096:
            raise c.Unreadable("More than 4096 marks")
        if [k for k in path if k != gap.SPACE] != [
            row.view.seq[i][0] for i in row.view.positions
        ]:
            raise ValueError("A nonspace decision changed")
        left, top, right, base = row.box
        if cuts[0] or cuts[-1] + left != right:
            raise ValueError("Line extent changed")
        regions.append(row.box)
        records.append(
            dict(
                resized=row.width,
                frames=row.n,
                decisions=row.view.seq,
                spaced=path,
                eligible=sum(t.permitted for t in row.view.sites),
                added=len(path) - len(row.view.seq),
            )
        )
        for k, x, y in zip(path, cuts[:-1], cuts[1:], strict=True):
            box = (x + left, top, y + left, base)
            ids.append(k)
            boxes.append(box)
            glyphs.append(Glyph.from_image(original.crop(box)))
    stream = bank.emit(ids, Folio(tuple(glyphs)))
    c.witness(original, stream, boxes)
    return c.Capture(
        stream,
        tuple(regions),
        tuple(boxes),
        tuple(records),
        sha256(original.tobytes()).hexdigest(),
        original.size,
    )


def verify(first, other):
    if (
        first.source != other.source
        or first.regions != other.regions
        or first.size != other.size
    ):
        raise ValueError("Changed original image")

    def core(capture):
        q = PairedStrip.loads(capture.stream.eqr)
        if q != capture.stream:
            raise ValueError("Damaged visual record")
        return tuple(v for v in q.reading.cells if v != marks.palette().glyphs[" "])

    if core(first) != core(other):
        raise ValueError("A single glyph changed, including its unnamed marks")


class Sensor:
    def __init__(self, net, rules, mode="gaps"):
        if mode not in MODES:
            raise ValueError("Select a spacing rule")
        self.net = net.eval()
        self.rules = rules
        self.mode = mode

    @torch.inference_mode()
    def __call__(self, raw):
        return draw(record(raw, self.net), self.rules, self.mode)

    @torch.inference_mode()
    def all(self, raw):
        observations = record(raw, self.net)
        result = {}
        for name in MODES:
            try:
                obj = draw(observations, self.rules, name)
            except c.Unreadable:
                obj = None
            if name != "parts" and obj:
                verify(result["parts"], obj)
            result[name] = obj
        return result
