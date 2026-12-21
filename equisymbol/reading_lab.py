"""Read and return editable marks on one local model. Open the printed loopback URL."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic
from hashlib import sha256

import numpy as np
from PIL import Image
from .visual_dialogue import answer_region
from radial.stream_folio import png
from . import coupled, reading_desk as desk, inspect_answer
from .visual_dialogue import exchange, ink, reading
from .visual_dialogue.workspace import encoded

UI = Path(__file__).with_name("desk_ui")
ASSETS = {
    "/coupled.js": (UI / "coupled.js", "text/javascript"),
    "/coupled.css": (UI / "coupled.css", "text/css"),
    "/station.jpg": (
        desk.SAMPLES / "printed-address/sources/station.jpg",
        "image/jpeg",
    ),
}


def shell():
    head = desk.shell()
    if head.count(b"</head>") != 1:
        raise ValueError("Unexpected desk version")
    return head.replace(
        b"</head>",
        b'<link rel="stylesheet" href="/coupled.css">\n<script defer src="/coupled.js"></script>\n</head>',
    )


def receipt(form, image):
    """Send the original crop and emitted ink separately. Preserve every vacancy."""
    fields = []
    for item in form.fields:
        row = dict(item)
        row.update(answer=None, witness=None)
        site = item["site"]
        box = form.boxes[site - 1] if site else None
        for name in ("answer", "witness"):
            key = item[name]
            if key is None:
                continue
            raw = form.packets[key]
            glyphs = reading.opaque(raw)
            if name == "witness":
                original = image.crop(tuple(box)).convert("RGBA")
                if (
                    len(glyphs) != 1
                    or glyphs.cells[0].rgba != original.tobytes()
                    or glyphs.cells[0].original().size != original.size
                ):
                    raise ValueError("The evidence differs from its location")
                preview = png(original.convert("RGB"))
            else:
                preview = exchange.preview(glyphs)
            row[name] = dict(
                stream=encoded(raw),
                digest=sha256(raw).hexdigest(),
                png=encoded(preview),
            )
        fields.append(dict(row, box=box))
    return dict(
        fields=fields, size=image.size, source=ink.visual_hash(image), policy="joint"
    )


def inspect(item):
    """Masks can be much larger than a region preview. Keep the binary mask and word."""
    w = item.word
    image = w.reply.turn.page.picture()
    grid = item.area.reading.estimate.mask
    mask = answer_region.expand(grid, image.size)
    mono = Image.fromarray(255 * mask.astype(np.uint8))
    raw = png(mono)
    region = dict(
        mask=encoded(raw),
        digest=sha256(raw).hexdigest(),
        size=image.size,
        area=int(mask.sum()),
        box=mono.getbbox(),
        preview=encoded(inspect_answer.highlight(image, raw)),
    )
    mark = w.crop.ink.cells[0].original()
    box = w.bounds
    actual = image.crop(tuple(box)).convert("RGBA")
    if mark.size != actual.size or mark.tobytes() != actual.tobytes():
        raise ValueError("Selected word differs from the original")
    return dict(
        answer=inspect_answer.result(w.answer),
        region=region,
        source=ink.visual_hash(image),
        word=dict(
            box=box,
            png=encoded(png(mark)),
            stream=encoded(w.crop.payload),
            digest=sha256(w.crop.payload).hexdigest(),
        ),
        views=w.reply.grids,
        mask_head=item.area.reading.weights,
        word_head=w.digest,
    )


class Tab(desk.Tab):
    def __init__(self, app):
        super().__init__(app._desk)
        self.app = app

    def act(self, msg, send):
        op = msg["op"]
        if op not in ("evidence", "amounts"):
            return super().act(msg, send)
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("The source changed. Ask again.")
        source = self.slot["page"]
        if source is None:
            raise ValueError("Open a photograph first.")
        accepted = {"op", "tab", "version"}
        if op == "evidence":
            accepted.update({"caption", "input"})
        if set(msg) - accepted:
            raise ValueError("Only an original page and question are accepted")
        start = monotonic()
        if op == "evidence":
            q = desk.question(self, msg)
            answer = inspect(self.app.inspect(q, page=source))
        else:
            image = source.picture()
            answer = receipt(self.app.amounts(image), image)
        return self.state() | {op: dict(answer, seconds=monotonic() - start)}


class Handler(desk.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        key = self.path.partition("?")[0]
        if key == "/":
            body, mime = shell(), "text/html"
        elif key in ASSETS:
            path, mime = ASSETS[key]
            body = path.read_bytes()
        else:
            return super().do_GET()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(desk.Room):
    """Same two isolated notebooks and one serial owner as the original desk."""

    def __init__(self, app, port=8198):
        super().__init__(app._desk, port)
        self.app = app
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        if msg["op"] != "hello":
            return super().dispatch(key, msg, send)
        with self.lock:
            for old, (stamp, t) in list(self.tabs.items()):
                if old == key or monotonic() - stamp > 1200:
                    self.tabs.pop(old)
                    t.close()
            while len(self.tabs) >= 2:
                self.tabs.popitem(last=False)[1][1].close()
            item = Tab(self.app)
            self.tabs[key] = (monotonic(), item)
            return item.state() | dict(model=self.app.about)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8198)
    parser.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    parser.add_argument("--folder", type=Path)
    a = parser.parse_args(argv)
    if not 0 <= a.port <= 65535:
        parser.error("Use 0 for a free port, or an integer from 1 to 65535.")
    with coupled.opened(a.device, a.folder) as engine, Room(engine, a.port) as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
