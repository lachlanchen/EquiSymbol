"""Return pictures and an EquiSymbol span address before optional readback.

Only anonymous Folios cross the neural boundary. No text projection survives
reopening a rendered file. Never open the browser's filenames or URLs.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import cached_property
from io import BytesIO
from time import perf_counter

from PIL import Image
from .glyph_input import as_glyph, Sequence
from .stream_token_marks import Pieces, Message
from .stream_edges import Edges
from .stream_folio import Folio, png
from .stream_ink_sheet import sheet, unpack
from . import stream_canvas_desk as io
from .stream_glance_cpu import Reader, MAX, PARAMETERS

FIT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"


def content(part, layer):
    """A token may end inside a letter."""
    if not isinstance(part, dict) or len(part) != 1:
        raise ValueError("One item per field")
    tag, data = next(iter(part.items()))
    if tag == "text":
        if not isinstance(data, str) or not 0 < len(data) <= 4096:
            raise ValueError("Enter text")
        return data, None
    if tag in ("bytes", "native", "partner"):
        if not isinstance(data, list) or not 0 < len(data) <= 16384:
            raise ValueError("Supply a token array")
        if tag == "bytes":
            parts = Pieces.external([io.raw(p, 16384) for p in data])
        else:
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in data):
                raise ValueError("Nonnegative token IDs required")
            parts = (Pieces.native if tag == "native" else Pieces.partner)(data)
        return parts.text, parts
    if tag not in ("mark", "photo", "stream", "frame"):
        raise ValueError("Unknown input")
    raw = io.raw(data, 10 << 20)
    if tag == "stream":
        return layer.unpack(raw), None
    if tag == "frame":
        return Folio.read(raw), None
    with Image.open(BytesIO(raw)) as im:
        if im.width * im.height > io.AREA or getattr(im, "n_frames", 1) != 1:
            raise ValueError("One still picture, up to two megapixels")
    return (raw if tag == "photo" else as_glyph(raw)), None


def message(layer, fields):
    if not isinstance(fields, list) or not 0 < len(fields) <= 33:
        raise ValueError("Supply one to 33 parts")
    values = []
    addresses = []
    for f in fields:
        item, parts = content(f, layer)
        values.append(item)
        addresses.append(parts)
    doc = layer.inspect(*values)
    if len(doc.visual) >= MAX or sum(g.width * g.height for g in doc.visual.cells) > 4000000:
        raise ValueError("Use a shorter page or smaller images")
    index = []
    names = []
    for record, value, pieces in zip(doc.index, values, addresses, strict=True):
        info = dict(record)
        if info["kind"] == "text":
            marks = info["offsets"]
            if pieces is not None:
                info.update(
                    tokenizer=pieces.kind, pieces=pieces.coordinates(marks), bytes_sha256=pieces.digest
                )
            names.extend(value[i:j] for i, j in zip(marks, marks[1:]))
        else:
            names.extend([None] * (info["stop"] - info["start"]))
        index.append(info)
    if len(names) != len(doc.visual):
        raise ValueError("Changed alignment")
    return Message(Sequence(doc.visual, tuple(index)), tuple(names))


def repaint(source, edit):
    """One cell override, addressed to exact sealed source pixels."""
    if not isinstance(edit, dict) or set(edit) != {"bind", "at", "mark"}:
        raise ValueError("Invalid patch")
    at = edit["at"]
    if (
        edit["bind"] != source.visual.fingerprint
        or not isinstance(at, int)
        or isinstance(at, bool)
        or not 0 <= at < len(source.visual)
    ):
        raise ValueError("The source changed. Read it again first.")
    glyph, _ = content({"mark": edit["mark"]}, None)
    page = list(source.visual.cells)
    page[at] = glyph.anonymous()
    if sum(g.width * g.height for g in page) > 4000000:
        raise ValueError("Use a smaller drawing")
    names = list(source.readings)
    names[at] = None
    visual = Folio(tuple(page))
    index = []
    for part in source.index:
        a, b = part["start"], part["stop"]
        if a <= at < b:
            # Clear the old reading and invalidate the edited token overlap.
            # A replacement is opaque even if it looks just like a known letter.
            part = dict(part, edit=at, visual=visual.take(range(a, b)).fingerprint)
            if "pieces" in part:
                part["pieces"] = list(part["pieces"])
                part["pieces"][at - a] = None
        index.append(part)
    return Message(Sequence(visual, tuple(index)), tuple(names))


def thumbnails(page):
    """Deduplicate transport without collapsing cell positions."""
    unique = {}
    addresses = []
    palette = []
    payload = 0
    for g in page.cells:
        key = (g.width, g.height, g.rgba)
        if key not in unique:
            b = png(g.original())
            payload += len(b)
            if payload > 10 << 20:
                raise ValueError("Use smaller pictures")
            unique[key] = len(unique)
            palette.append(io.data(b))
        addresses.append(unique[key])
    return dict(ink=page.fingerprint, order=addresses, pictures=palette)


def projection(doc, answer):
    info = doc.interpret(answer)
    origins = []
    offsets = [p["start"] for p in doc.index]
    for i in range(answer.start, answer.stop):
        part = bisect_right(offsets, i) - 1
        meta = doc.index[part]
        origins.append(
            dict(part=part, pieces=meta["pieces"][i - offsets[part]] if "pieces" in meta else None)
        )
    return dict(**info, origins=origins)


class Excerpt:
    """The process keeps model assets. Pages belong to the current call."""

    def __init__(self, joint, fit=FIT, *, camera=None, reader=None):
        self.joint = joint
        self.fit = fit
        self._camera = camera
        self._reader = reader

    @cached_property
    def camera(self):
        if self._camera is not None:
            return self._camera
        from .stream_auto_input import load

        return load()

    @cached_property
    def reader(self):
        if self._reader is not None:
            return self._reader
        return Reader.load(self.fit)

    def request(self, obj):
        if (
            set(obj) - {"edit"} != {"op", "question", "page", "projection"}
            or obj["op"] != "excerpt"
            or not isinstance(obj["projection"], bool)
        ):
            raise ValueError("Request a single visual excerpt")
        t = perf_counter()
        q = message(self.camera, obj["question"])
        p = message(self.camera, obj["page"])
        initial = p.visual.fingerprint
        if obj.get("edit") is not None:
            p = repaint(p, obj["edit"])
        if len(p.visual) + len(q.visual) > MAX:
            raise ValueError("At most 960 cells across the question and page")
        inputs = perf_counter()
        model = self.reader
        ready = perf_counter()
        answer = model.select(q.visual, p.visual)
        end = perf_counter()
        edge, errors = Edges.receive(answer.coordinate)
        if any(errors) or edge.left != answer.start or edge.subset(p.visual) != answer.pictures:
            raise ArithmeticError("Changed span address")
        paper = sheet(answer.pictures)
        if unpack(paper) != answer.pictures:
            raise ArithmeticError("Changed return pictures")
        result = dict(
            event="excerpt",
            model=self.fit,
            parameters=PARAMETERS,
            question=thumbnails(q.visual),
            initial=initial,
            page=thumbnails(p.visual),
            axes=[
                {
                    k: row[k]
                    for k in (
                        "kind",
                        "start",
                        "stop",
                        "mode",
                        "edit",
                        "turns",
                        "skew",
                        "size",
                        "boxes",
                        "tokenizer",
                    )
                    if k in row
                }
                for row in p.index
            ],
            result=dict(
                ink=answer.pictures.fingerprint,
                start=answer.start,
                stop=answer.stop,
                probability=answer.probability,
                second=answer.alternative,
                address=io.data(answer.coordinate),
                sheet=io.data(paper),
                frames=[io.data(f) for f in answer.pictures.pages(columns=16)],
                packet=io.recording(self.joint, answer.pictures),
            ),
        )
        result["projection"] = projection(p, answer) if obj["projection"] else None
        result["seconds"] = dict(
            inputs=inputs - t, restore=ready - inputs, read=end - ready, exports=perf_counter() - end
        )
        return result
