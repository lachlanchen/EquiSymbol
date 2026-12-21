"""A local Sightline reader with two optional inspections of the current source.

python -m equisymbol.inspect_answer

Standard questions use the original model. An inspection is a fresh reading of
a single source, independent of the conversation and the other inspection.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic

from PIL import Image, ImageFilter, ImageOps
import numpy as np

from radial.stream_folio import png
from . import answer_with_region as area, check_answer, sightline_model as app
from . import sightline_room as room
from .visual_dialogue import exchange, reading, shared_reader
from .visual_dialogue.workspace import decoded, encoded

EXTRAS = Path(__file__).with_name("inspection_ui")


class Inspection:
    """One live backbone, two updates shared by both tools."""

    def __init__(self, reader):
        self.reader = base = reader
        self.panel = panel = check_answer.Panel(base)
        # The view shares all model objects and the reentrant lock. The base
        # itself must always retain the ordinary metadata for unassisted chat.
        about = dict(base.about)
        components = dict(about["components"])
        delta = panel.deltas["ink"]
        components.update(
            location=0, adaptation=sum(p.numel() for p in delta.parameters())
        )
        about.update(
            source=base.about["source"] + " + ink (research)",
            arm="ink",
            adapter_sha256=panel.model["updates"]["ink"],
            spatial=None,
            components=components,
            parameters=sum(components.values()),
        )
        view = shared_reader.Reader(base.net, base.proc, about, eye=base.camera.eye)
        view.lock = base.lock
        self._point = area.Point(view)
        self.parameters = panel.model["total_parameters"] + len(self._point.coeff)

    def locate(self, question, page, stroke=None):
        reader = self.reader
        with reader.lock, self.panel.deltas["ink"].apply_to(reader.net.model):
            return self._point.ask(question, page=page, before_feedback=stroke)

    def compare(self, question, page):
        return self.panel.ask(question, page=page, full=True)


def result(answer):
    return dict(
        text=answer.text,
        stop=answer.stop,
        complete=answer.complete,
        hash=answer.displayed.ink.fingerprint,
        raw=answer.raw.fingerprint,
        steps=len(answer.feedback),
        stream=encoded(answer.displayed.payload),
        png=encoded(exchange.preview(answer.displayed.ink)),
    )


def compared(check):
    return dict(
        budget=shared_reader.prompt.PAGE,
        status=check.decision.status,
        selected=check_answer.label(check.decision.selected),
        rows=[
            dict(
                id=check_answer.label(k),
                view=k[0],
                name=k[1],
                witness=k in check.decision.matches,
                answer=result(check.replies[k].answer),
            )
            for k in check.decision.calls
        ],
    )


def highlight(source, byte_mask):
    """Return a labelled-in-the-UI preview only. Never used for model input."""
    image = source.convert("RGB")
    with Image.open(BytesIO(byte_mask)) as f:
        if f.size != source.size or f.mode != "L":
            raise ValueError("Mask must use the source geometry")
        image.thumbnail((1060, 730))
        mask = f.resize(image.size, Image.Resampling.NEAREST)
    if mask.getbbox() is None:
        return png(image)
    # Paired light and dark edges remain visible on both kinds of background.
    dim = Image.blend(
        ImageOps.grayscale(image).convert("RGB"),
        Image.new("RGB", image.size, "#0e2e28"),
        0.53,
    )
    overlay = Image.composite(image, dim, mask)
    a = np.asarray(mask.filter(ImageFilter.MaxFilter(5)))
    b = np.asarray(mask)
    c = np.asarray(mask.filter(ImageFilter.MinFilter(3)))
    overlay.paste("#0f3e34", (0, 0, *image.size), Image.fromarray(a - b))
    overlay.paste("#e4ff8c", (0, 0, *image.size), Image.fromarray(b - c))
    return png(overlay)


def located(reply):
    source = reply.reply.turn.page.picture()
    record, files = area.pack_selection(source, reply.estimate, reply.weights)
    mask = files["mask.png"]
    tiles = [
        dict(bounds=v["box"], id=v["fingerprint"], packet=encoded(files[v["file"]]))
        for v in record["tiles"]
    ]
    return dict(
        budget=area.r.BUDGET,
        answer=result(reply.answer),
        mask=encoded(mask),
        digest=sha256(mask).hexdigest(),
        size=source.size,
        area=record["area"],
        box=record["box"],
        tiles=tiles,
        unstable=record["near_boundary"],
        preview=encoded(highlight(source, mask)),
    )


def picture(value):
    """Read one downloaded EQG as a full-size picture even if all marks are unknown."""
    seq = reading.opaque(decoded(value))
    if len(seq.cells) != 1:
        raise ValueError("Choose one glyph tile")
    glyph = seq.cells[0]
    if glyph.width * glyph.height > area.MAX_TILE:
        raise ValueError("Open smaller selections")
    return dict(kind="image", value=encoded(png(glyph.original())))


def inspect(engine, tab, msg, send):
    """Read inputs without replacing the ordinary question, answer or chat cache."""
    if msg.get("tab") != tab.token or msg.get("version") != tab.epoch:
        raise ValueError("The source changed. Ask again.")
    page = tab.slot["page"]
    if page is None:
        raise ValueError("Open a source first.")
    q = (
        room.material(engine.reader, msg["input"])
        if "input" in msg
        else tab.slot["question"]
    )
    if q is None:
        raise ValueError("Ask in text, a picture or a glyph stream.")
    if "caption" in msg:
        caption = room.workspace.input_value(dict(kind="text", value=msg["caption"]))
        raw = png(q.picture()) if q.page is not None else q
        q = engine.reader.compose(raw, "\n" + caption)
    send(dict(event="reading", question=room.describe(q)))
    tick = monotonic()
    if msg["op"] == "locate":
        reply = engine.locate(q, page, lambda i, a: send(dict(event="stroke", index=i)))
        response = located(reply)
    elif msg["op"] == "compare":
        response = compared(engine.compare(q, page))
    else:
        raise ValueError("Choose a photo tool")
    return tab.state() | dict(record=response, seconds=monotonic() - tick)


class Handler(room.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name not in ("/app.js", "/style.css"):
            return super().do_GET()
        file, mime = room.FILES[name]
        body = b"\n".join(((room.UI / file).read_bytes(), (EXTRAS / file).read_bytes()))
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(room.Room):
    def __init__(self, engine, port=8198):
        super().__init__(engine.reader, port)
        self.engine = engine
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        op = msg["op"]
        if op in ("locate", "compare"):
            with self.lock:
                if key not in self.tabs:
                    raise ValueError("Open a new chat.")
                last, tab = self.tabs[key]
                if monotonic() - last > 1200:
                    self.tabs.pop(key)
                    tab.close()
                    raise ValueError("Open a new chat.")
                self.tabs.move_to_end(key)
                try:
                    return inspect(self.engine, tab, msg, send)
                finally:
                    self.tabs[key] = monotonic(), tab
        if (
            op == "put"
            and msg.get("field") == "page"
            and isinstance(msg.get("input"), dict)
        ):
            item = msg["input"]
            if item.get("kind") == "cut":
                msg = dict(msg, input=picture(item["value"]))
        return super().dispatch(key, msg, send)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    parser.add_argument("--port", type=int, default=8198)
    parser.add_argument("--folder")
    opt = parser.parse_args(argv)
    if not 0 <= opt.port <= 65535:
        parser.error("Use a port from 0 to 65535")
    if not area.MODEL.is_file() or not area.RECEIPT.is_file():
        parser.error("Install the spatial model and its receipt first.")
    with app.opened(opt.device, opt.folder) as reader, Room(
        Inspection(reader), opt.port
    ) as desk:
        print(f"http://127.0.0.1:{desk.server_port}/", flush=True)
        try:
            desk.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
