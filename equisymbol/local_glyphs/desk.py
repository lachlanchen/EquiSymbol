"""Retain temporary glyphs at the boundary of the normal Read & Write desk."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

from PIL import Image, ImageOps
from safetensors.torch import load_file
from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.following_ink import desk
from equisymbol.following_ink.runs import ALPHABET
from equisymbol.ink_translation.desk import Answer
from equisymbol.ink_translation import service, addresses as a
from equisymbol.reading_order import application as bridge
from . import pen, message, simplex, symbols

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "insert.js"
PLACE = re.compile(r"[{]([1-8])[}]")


def weight(engine, path, digest):
    if sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError("The temporary alphabet has changed")
    tables = simplex.Tables.from_writer(engine.writer, "frame")
    tables.load_state_dict(load_file(str(path)), strict=True)
    return tables.eval().requires_grad_(False)


def attach(ink, text, photos):
    if not isinstance(text, str) or not 1 <= len(photos) <= symbols.CAP:
        raise ValueError("Type a message and select one to eight small pictures")
    line = a.printed(text)
    original = message.plain(ink, line).original.cells
    images = []
    for item in photos:
        if not isinstance(item, Image.Image) or max(item.size) > 512:
            raise ValueError(
                "Choose each drawing as a picture up to 512 pixels on a side"
            )
        images.append(Glyph.from_image(ImageOps.exif_transpose(item)))
    i = 0
    cells = []
    used = set()
    for match in PLACE.finditer(line):
        index = int(match[1]) - 1
        if index >= len(images):
            raise ValueError("A numbered position is missing its drawing")
        cells.extend(original[i : match.start()])
        cells.append(images[index])
        used.add(index)
        i = match.end()
    cells.extend(original[i:])
    if len(used) != len(images):
        raise ValueError("Give every drawing a numbered position, starting with {1}")
    if sum(g.width * g.height for g in cells) > 2_000_000:
        raise ValueError("Use a smaller set of inline pictures")
    strip = Folio(tuple(cells))
    return PairedStrip(strip, strip).eqr


def analyze(ink, text):
    names = []
    for v in text:
        k = ink.inverse.get(a.pixels(v))
        names.append(ink.names[k] if k is not None else symbols.OPAQUE)
    return "".join(names)


class Studio:
    def __init__(self, original, tables, sha):
        self.original = original
        self.reader = original.reader
        self.writer = original.writer
        self.tables = tables
        self.digest = sha

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        multiple=True,
        replace=None,
        progress=None,
    ):
        if operation != "items":
            return self.original.submit(
                page,
                operation,
                question,
                multiple=multiple,
                replace=replace,
                progress=progress,
            )
        if replace is not None or question is not None:
            raise ValueError("Use a single message without an edit")
        t = perf_counter()
        src = self.reader.read(a.printed(page) if isinstance(page, str) else page)
        pair = PairedStrip.loads(src.eqr)
        x = message.Message.read(self.writer.ink, self.writer.english, pair)
        t1 = perf_counter()
        live = []

        def display(i, j, data):
            if progress:
                for cell in data[0]:
                    progress(len(live), cell)
                    live.append(cell)
            return data

        y = pen.write(
            self.writer.writer, self.tables, self.writer.ink, [x], replace=display
        )[0]
        if y.actions != y.proposed:
            raise ValueError("A visible feedback group changed")
        after = PairedStrip.loads(y.packet) if y.packet else None
        observed = None
        if after:
            observed = self.reader.read(y.packet)
            if PairedStrip.loads(observed.eqr) != after:
                raise ValueError("Written pixels changed at the reader")
            if progress and after.original.cells != tuple(live):
                raise ValueError("Stream and final write differ")
        returned = [k - ALPHABET for k in y.actions if k >= ALPHABET]
        count = Counter(x.occurrence)
        supply = Counter(returned)
        answer = analyze(self.writer.ink, after.reading.cells) if after else ""
        literal = analyze(self.writer.ink, pair.reading.cells)
        consistent = count == supply and Counter(symbols.names(literal)) == Counter(
            symbols.names(answer)
        )
        trace = dict(
            weights=self.writer.sha,
            temporary=self.digest,
            source_marks=len(pair),
            complete=y.stop == "eos" and bool(answer.strip()),
            parts=[dict(stop=y.stop, actions=len(y.actions))],
            glyphs=len(after) if after else 0,
            unknown_english=0,
            actions=list(y.actions),
            lengths=list(y.lengths),
            locations=list(x.locations),
            sent=x.occurrence,
            returned=returned,
            consistent=consistent,
            seconds=perf_counter() - t1,
        )
        return Answer(
            src,
            None,
            observed,
            dict(
                operation="translate",
                reader=self.reader.model,
                page_cells=len(pair),
                input_sha256=sha256(src.eqr).hexdigest(),
                reading_seconds=t1 - t,
                translation=trace,
                seconds=perf_counter() - t,
                status="shown" if after else "empty",
                reply_sha256=sha256(observed.eqr).hexdigest() if observed else None,
            ),
        )


class Page(desk.Page):
    def push(self, **data):
        if data.get("trace", {}).get("translation", {}).get("temporary"):
            return service.Page.push(self, **data)
        return super().push(**data)

    def do_POST(self):
        if self.path != "/inline":
            return super().do_POST()
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("X-EquiSymbol") != self.server.key
        ):
            return self.send_error(403)
        n = self.headers.get("Content-Length", "")
        if not n.isdecimal() or len(n) > 8 or not 1 <= int(n) < 6 << 20:
            return self.send_error(413)
        data = self.rfile.read(int(n))
        if not self.server.lock.acquire(blocking=False):
            return self.send_error(409)
        try:
            try:
                args = json.loads(data)
                pictures = args["images"]
                if not isinstance(pictures, list) or not 1 <= len(pictures) <= 8:
                    raise ValueError("Choose one to eight drawings")
                photos = []
                for item in pictures:
                    photo = service.field(item)
                    if not isinstance(photo, Image.Image) or max(photo.size) > 512:
                        raise ValueError(
                            "Use single pictures up to 512 pixels on a side"
                        )
                    photos.append(photo)
                packet = attach(self.server.desk.writer.ink, args["text"], photos)
                body = dict(kind="file", value=service.encode(packet))
            except (
                TypeError,
                ValueError,
                KeyError,
                OverflowError,
                RecursionError,
            ) as err:
                body = dict(error=str(err)[:160])
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.headers_for("application/json", len(raw))
            self.wfile.write(raw)
        finally:
            self.server.lock.release()


def ui(allowed=()):
    src = (bridge.ui(allowed) if allowed else desk.assemble()).decode()
    for key, value in [
        ("mode: task,", 'mode: useLocal ? "items" : task,'),
        (
            "value:edit.packet} : p.build(),",
            "value:edit.packet} : await itemInput(useLocal),",
        ),
        (
            "const task = mode();",
            'const task = mode();\n  const useLocal = task === "translate" && !edit && $("keepObjects").checked;',
        ),
        (
            "if (result.trace.translation?.provenance && result.answer) explain(result);",
            "if (result.trace.translation?.provenance && result.answer) explain(result);\n  if(result.trace.translation?.temporary) itemReport(result.trace.translation);",
        ),
    ]:
        if src.count(key) != 1:
            raise ValueError(
                "Check the reading controls before updating the visual desk"
            )
        src = src.replace(key, value)
    return src.encode() + b"\n" + SCRIPT.read_bytes()


class Local(desk.Local):
    def __init__(self, studio, allowed=(), port=0):
        script = ui(allowed)
        super().__init__(studio, port)
        self.script = script
        self.RequestHandlerClass = Page
