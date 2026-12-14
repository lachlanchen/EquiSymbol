"""Local glyph canvas. Four boundaries, no server-side request memory.

The browser carries the page as framed PNGs. The context network receives
only a Folio and positions. The optional name request has its own, narrower
schema and accepts only a greyscale stamp sheet. No sidecar accompanies the
individual glyphs into either learned part.
"""

from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from math import exp
from time import perf_counter

from PIL import Image, ImageOps

from . import stream_page_fill as model
from .stream_folio import Folio, Glyph, png
from .stream_ink_sheet import sheet, unpack
from .stream_exchange import dumps, loads
from .stream_vision import image_from

SLOTS = 768
AREA = 2_000_000
BODY = 14 * 1024 * 1024


def data(raw):
    return b64encode(raw).decode("ascii")


def raw(blob, max_bytes=BODY):
    if not isinstance(blob, str) or not blob or len(blob) > ((max_bytes + 2) // 3) * 4:
        raise ValueError("Use a smaller binary file.")
    try:
        value = b64decode(blob, validate=True)
    except Base64Error as e:
        raise ValueError("Bad file encoding.") from e
    if not 0 < len(value) <= max_bytes:
        raise ValueError("This file is too large.")
    return value


def valid(page):
    if (
        not isinstance(page, Folio)
        or not 0 < len(page) <= SLOTS
        or sum(c.width * c.height for c in page.cells) > AREA
    ):
        raise ValueError("Use a shorter passage or a smaller image (1–768 cells, up to 2 MP).")
    return page.strip_labels()


def receive(parts):
    if (
        not isinstance(parts, list)
        or not 1 <= len(parts) <= SLOTS
        or any(not isinstance(x, str) for x in parts)
    ):
        raise ValueError("Supply the framed page.")
    if sum(len(x) for x in parts) > BODY:
        raise ValueError("Use a smaller page.")
    return valid(Folio.join([raw(x) for x in parts]))


def package(page):
    page = valid(page)
    printed = list(page.pages(columns=16))
    if Folio.join(printed) != page:
        raise ArithmeticError("Frame changed.")
    ink = [png(c.original()) for c in page.cells]
    if sum(map(len, printed + ink)) > BODY // 2:
        raise ValueError("Please use fewer cells.")
    return dict(surface=page.fingerprint, frames=list(map(data, printed)), cells=list(map(data, ink)))


def cell_ids(value, length):
    if not isinstance(value, list):
        raise ValueError("Expected a list of cells.")
    slots = model.validate(value, length)
    if tuple(sorted(slots)) != slots:
        raise ValueError("Use reading order.")
    return slots


def only(obj, *keys):
    if set(obj) != {"op", "step", *keys}:
        raise ValueError("Unexpected content at this image boundary.")


def read_marks(blob):
    """Accept unaltered L output or an editor's exact RGB/opaque RGBA greys."""
    if not 0 < len(blob) <= 3 * 1024**2:
        raise ValueError("Choose a stamp sheet.")
    with Image.open(BytesIO(blob)) as pic:
        if (
            pic.format != "PNG"
            or pic.height != 16
            or pic.width % 16
            or pic.width > 16 * SLOTS
            or pic.mode not in ("L", "RGB", "RGBA")
            or getattr(pic, "n_frames", 1) != 1
            or "transparency" in pic.info
        ):
            raise ValueError("Choose one 16 px high row of 16 × 16 grey stamps.")
        if pic.mode == "L":
            model.read_sheet(blob)
            return blob
        layers = pic.split()
        if (
            layers[0].tobytes() != layers[1].tobytes()
            or layers[1].tobytes() != layers[2].tobytes()
            or (pic.mode == "RGBA" and layers[3].getextrema() != (255, 255))
        ):
            raise ValueError("Keep stamps opaque and greyscale.")
        return png(layers[0])


def recording(joint, page):
    page = valid(page)
    tape = joint.encode(page)
    wire = dumps(tape)
    result = joint.read(loads(wire, joint))
    if result.cells.strip_labels() != page or any(a or b for a, b in result.errors):
        raise ArithmeticError("Packet lost ink.")
    return dict(
        eqg=data(wire),
        images=[i for i, _ in result.objects],
        bank=len(tape.bank),
        codewords=len(result.addresses),
        surface=page.fingerprint,
    )


class Canvas:
    def __init__(self, joint):
        self.joint = joint

    @cached_property
    def painter(self):
        if not model.RELEASE:
            raise ValueError("The page painter needs verified local weights.")
        return model.Restorer.load()

    @cached_property
    def interpreter(self):
        if not model.RELEASE:
            raise ValueError("The image reader needs verified local weights.")
        return model.Interpreter.load()

    @cached_property
    def print_reader(self):
        from .stream_open_print import OpenPrint

        return OpenPrint.load(illustrated=True, device="cpu")

    def source(self, obj):
        mode = obj.get("kind")
        gaps = []
        if mode in ("type", "shape"):
            only(obj, "kind", "line")
            t = obj["line"]
            if not isinstance(t, str) or not 1 <= len(t) <= SLOTS:
                raise ValueError("Use 1–768 characters.")
            positions = [i for i, x in enumerate(t) if x == "□"]
            if mode == "shape":
                from .stream_shaping import Shaper

                shaped = Shaper()(t)
                page = shaped.cells
                for i in positions:
                    interval = shaped.locate(i, i + 1)
                    if not interval or interval[1] - interval[0] != 1:
                        raise ValueError("A square must occupy its own print cell.")
                    gaps.append(interval[0])
            else:
                page = self.joint.alphabet.spelling.render(t.encode())
                if len(page) != len(t):
                    raise ValueError("Unexpected print length.")
                gaps = positions
        elif mode == "frames":
            only(obj, "kind", "frames")
            page = receive(obj["frames"])
        elif mode in ("eqg", "sheet", "photo", "drawing"):
            only(obj, "kind", "file")
            blob = raw(obj["file"])
            if mode == "eqg":
                page = self.joint.read(loads(blob, self.joint)).cells
            elif mode == "sheet":
                page = unpack(blob)
            else:
                pic = ImageOps.exif_transpose(image_from(blob))
                if pic.width * pic.height > AREA:
                    raise ValueError("Use an image of up to 2 MP.")
                if mode == "drawing":
                    page = Folio((Glyph.from_image(pic),))
                else:
                    page = self.print_reader.observe(pic).view(regions=True).visual
        else:
            raise ValueError("Unknown source format.")
        return dict(page=package(page), gaps=gaps)

    def request(self, obj):
        if not isinstance(obj, dict) or obj.get("op") != "canvas":
            raise ValueError("Unknown request.")
        stage = obj.get("step")
        if stage == "source":
            return self.source(obj)
        if stage == "stamp":
            only(obj, "frames", "address", "file")
            p = receive(obj["frames"])
            (j,) = cell_ids([obj["address"]], len(p))
            glyph = Glyph.from_image(ImageOps.exif_transpose(image_from(raw(obj["file"]))))
            return dict(page=package(Folio((*p.cells[:j], glyph, *p.cells[j + 1 :]))))
        if stage == "paint":
            only(obj, "frames", "gaps")
            p = receive(obj["frames"])
            gaps = cell_ids(obj["gaps"], len(p))
            art = self.painter.render(p, gaps, sites=gaps or tuple(range(len(p))))
            return dict(
                stamps=data(art.marks),
                positions=art.order,
                source=p.fingerprint,
                result=package(art.apply(p)),
                digest=sha256(art.marks).hexdigest(),
            )
        if stage == "replace":
            only(obj, "frames", "positions", "stamps")
            p = receive(obj["frames"])
            positions = cell_ids(obj["positions"], len(p))
            b = read_marks(raw(obj["stamps"]))
            art = model.Drawing(b, positions, len(p))
            return dict(
                stamps=data(b),
                positions=art.order,
                source=p.fingerprint,
                result=package(art.apply(p)),
                digest=sha256(b).hexdigest(),
            )
        if stage == "read":
            # The only inputs specific to this operation are the image itself
            # and a threshold for naming or keeping an addressed picture.
            only(obj, "stamps", "minimum")
            floor = obj["minimum"]
            if type(floor) not in (float, int) or not 0 <= floor <= 1:
                raise ValueError("Use a probability.")
            b = read_marks(raw(obj["stamps"]))
            eye = self.interpreter.read(b)
            words = eye.suggestions(floor)
            cells = []
            for s, g in zip(words, model.page_of(b).cells, strict=True):
                if s is None:
                    cells.append(g)
                else:
                    one = self.joint.alphabet.spelling.render(s.encode())
                    if len(one) != 1:
                        raise ArithmeticError("Invalid optical answer.")
                    cells.append(one.cells[0].anonymous())
            return dict(
                names=words,
                confidence=[exp(x) for x in eye.logp],
                digest=eye.image,
                wire=recording(self.joint, Folio(tuple(cells))),
            )
        if stage == "export":
            only(obj, "frames", "format")
            page = receive(obj["frames"])
            if obj["format"] == "html":
                blob = sheet(page)
                if unpack(blob) != page:
                    raise ArithmeticError("Picture sheet changed.")
                return dict(html=data(blob), surface=page.fingerprint)
            if obj["format"] == "eqg":
                return recording(self.joint, page)
            raise ValueError("Use HTML or EquiSymbol.")
        raise ValueError("Unknown operation.")


def handle(desk, obj):
    # Keep learned parameters, never uploaded pages or previous answers.
    if not hasattr(desk, "canvas_reader"):
        desk.canvas_reader = Canvas(desk.agent.joint)
    start = perf_counter()
    answer = desk.canvas_reader.request(obj)
    return dict(event="canvas", step=obj["step"], seconds=perf_counter() - start, **answer)
