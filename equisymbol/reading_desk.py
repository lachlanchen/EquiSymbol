"""Read, converse and point to actual glyphs on one local visual model.

Run python -m equisymbol.reading_desk, then open the loopback address.
A new question starts from its visible page unless Follow up is checked.
Historical selections, quotations, spatial inspections and paired readings
are explicitly requested. No files from an evaluation set are served.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

from PIL import Image
from radial.stream_folio import png
from . import (
    catalogue_room,
    inspect_answer,
    read_illustrated,
    sightline_room as base,
)
from .visual_dialogue import (
    exchange,
    foveal,
    illustrated_reading,
    layout,
    letter_reader,
    reading,
    reading_notebook as notebook,
    workspace,
)
from .visual_dialogue.workspace import decoded, encoded


class Engine:
    """Explicitly share vision, vocabulary, language stack and lock."""

    def __init__(self, reader, book, photo, letters):
        if not (reader is book.reader is photo.reader is letters.owner):
            raise ValueError("Every operation must share the same reader")
        self.reader = reader
        self.book = book
        self.photo = photo
        self.letters = letters

    def about(self):
        components = dict(self.book.about["components"])
        extra = self.photo.parameters - self.reader.about["parameters"]
        components.update(
            inspections=extra,
            marks=sum(p.numel() for p in self.letters.detector.parameters()),
        )
        return dict(
            self.reader.about,
            components=components,
            parameters=sum(components.values()),
            views=sorted(set(foveal.UNIFORM).intersection(self.reader.about["views"])),
            edition=self.book.edition,
            policy=self.book.policy,
        )


@contextmanager
def opened(device="0", folder=None):
    with illustrated_reading.opened(
        read_illustrated.weights(), "deferred", "commons", device, folder
    ) as book:
        r = book.reader
        yield Engine(r, book, inspect_answer.Inspection(r), letter_reader.Reader(r))


def plate(value):
    """Put the actual returned glyphs at native scale on a fresh sheet.

    No character hint or label goes along. White gutters allow users to
    intervene on one drawing without redetecting shapes or shrinking the whole
    sequence to the height of a text line.
    """
    strip = reading.opaque(decoded(value))
    if not 1 <= len(strip) <= 12:
        raise ValueError("Select from one to twelve drawings")
    margin = 24
    w = sum(g.width + margin for g in strip.cells) + margin
    h = max(g.height for g in strip.cells) + 2 * margin
    if max(w, h) > 8192 or w * h > 16_000_000:
        raise ValueError("The selected drawings need a smaller page")
    layer = Image.new("RGB", (w, h), "white")
    x = margin
    slots = []
    for mark in strip.cells:
        y = (h - mark.height) // 2
        original = mark.original()
        if original.getextrema()[3][0] != 255:
            raise ValueError(
                "This view needs opaque ink. Use the original strip for transparency."
            )
        layer.paste(original.convert("RGB"), (x, y))
        slots.append(layout.Place((x, y, x + mark.width, y + mark.height), 0, 1.0))
        x += mark.width + margin
    placed = reading.take(layout.Page.take(layer, slots))
    if placed.glyphs != strip:
        raise ArithmeticError("The received drawings changed during placement")
    return placed


def question(tab, msg):
    q = (
        base.material(tab.reader, msg["input"])
        if "input" in msg
        else tab.slot["question"]
    )
    if q is None:
        raise ValueError("Type a question or open a picture or saved stream.")
    if "caption" in msg:
        extra = workspace.input_value(dict(kind="text", value=msg["caption"]))
        item = png(q.picture()) if q.page is not None else q
        q = tab.reader.compose(item, "\n" + extra)
    return q


def writing(packet, first, elapsed):
    reply = packet.reply
    out = reply.answer
    record = reply.turn.result
    return dict(
        text=out.text,
        stop=out.stop,
        complete=out.complete,
        path=packet.plan["route"],
        view=reply.mode,
        stream=encoded(out.displayed.payload),
        png=encoded(exchange.preview(out.displayed.ink)),
        raw=out.raw.fingerprint,
        hash=out.displayed.ink.fingerprint,
        grids=reply.grids,
        positions=record.prompt_positions,
        reused=record.reused,
        count=len(out.feedback),
        size=len(out.displayed.ink),
        first=first,
        seconds=elapsed,
        memory=reply.about["notebook"],
        opened=reply.about["opened_page"],
    )


def quote(engine, tab, msg, send):
    """Return the received command, the addressing views and the exact selected ink."""
    if set(msg) - {"tab", "version", "op", "input", "caption", "sight"}:
        raise ValueError("Select a source and ask a question without a location")
    source = tab.slot["page"]
    if source is None:
        raise ValueError("Open an upright page with drawings in the text")
    q = question(tab, msg)
    send(dict(event="reading", question=base.describe(q)))
    start = monotonic()
    ev = engine.letters.ask(
        q, page=source.picture(), visual=workspace.flag(msg, "sight")
    )
    meta, files = ev.export()
    answer = {
        k: encoded(v)
        for k, v in files.items()
        if k in ("answer.png", "command.eqg", "answer.eqg")
    }
    previews = []
    for j in range(meta["output"]["views"]):
        image = ev.page.print(j)
        image.thumbnail((1400, 900))
        previews.append(encoded(png(image)))
    return tab.state() | dict(
        quote=dict(
            record=meta, images=answer, previews=previews, seconds=monotonic() - start
        )
    )


class Tab(base.Tab):
    def __init__(self, engine):
        super().__init__(engine.reader)
        self.engine = engine
        self.chat = notebook.Notebook(self.reader)

    def replace(self, field, item):
        if field != "question":
            return super().replace(field, item)
        preview = base.describe(item)
        self.chat.forget()
        self.slot[field] = item
        self.reply = None
        self.epoch += 1
        return self.state() | dict(view=preview, field=field)

    def act(self, msg, send):
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("The open source changed. Ask again.")
        op = msg["op"]
        if op == "drawings":
            return catalogue_room.draw(self, self.engine.book, msg, send)
        if op in ("compare", "locate"):
            return inspect_answer.inspect(self.engine.photo, self, msg, send)
        if op == "quote":
            return quote(self.engine, self, msg, send)
        if (
            op == "put"
            and msg.get("field") == "page"
            and isinstance(msg.get("input"), dict)
        ):
            content = msg["input"]
            if content.get("kind") == "cut":
                msg = dict(msg, input=inspect_answer.picture(content["value"]))
            elif content.get("kind") == "plate" and set(content) == {"kind", "value"}:
                return self.replace("page", plate(content["value"]))
        return super().act(msg, send)

    def read(self, msg, send):
        start = monotonic()
        follow = workspace.flag(msg, "follow")
        visual = workspace.flag(msg, "sight")
        document = workspace.flag(msg, "document")
        mode = msg.get("view", "whole")
        if mode not in foveal.UNIFORM or mode not in self.reader.about["views"]:
            raise ValueError("Select a supported view")
        q = question(self, msg)
        send(dict(event="reading", question=base.describe(q)))
        first = None

        def mark(i, action):
            nonlocal first
            if first is None:
                first = monotonic() - start
            send(
                dict(
                    event="mark",
                    index=i,
                    count=len(action.surface),
                    boundary=action.boundary,
                    png=encoded(exchange.preview(action.surface))
                    if len(action.surface)
                    else None,
                )
            )

        with self.chat.tentative():
            packet = self.chat.ask(
                q,
                page=None if follow else self.slot["page"],
                mode=mode,
                follow=follow,
                sight=visual,
                document=document,
                limit=None if document else msg.get("limit", 192),
                before_feedback=mark,
            )
            data = writing(packet, first, monotonic() - start)
        self.reply = packet.reply
        self.slot["question"] = q
        self.epoch += 1
        return self.state() | dict(answer=data)


UI = Path(__file__).with_name("desk_ui")
SAMPLES = Path("evidence/stream-v1")
ASSETS = {
    "/desk.js": (UI / "desk.js", "text/javascript"),
    "/desk.css": (UI / "desk.css", "text/css"),
    "/tables.png": (SAMPLES / "sightline/article.png", "image/png"),
    "/marks-en.png": (SAMPLES / "reading-desk/parcel-en-0.png", "image/png"),
    "/marks-zh.png": (SAMPLES / "reading-desk/parcel-zh-0.png", "image/png"),
    "/cup.png": (SAMPLES / "answer-region/coffee.png", "image/png"),
}


def shell():
    html = (base.UI / "index.html").read_text(encoding="utf-8")
    if html.count("</head>") != 1:
        raise ValueError("Check interface version")
    return (
        html.replace("Sightline · EquiSymbol", "Reading desk · EquiSymbol").replace(
            "</head>",
            '<link rel="stylesheet" href="/desk.css">\n<script defer src="/desk.js"></script>\n</head>',
        )
    ).encode()


class Handler(inspect_answer.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        target = self.path.partition("?")[0]
        if target == "/":
            body, mime = shell(), "text/html"
        elif target in ASSETS:
            path, mime = ASSETS[target]
            body = path.read_bytes()
        else:
            return super().do_GET()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(base.Room):
    """Two private browser tabs over one serialized model owner."""

    def __init__(self, engine, port=8198):
        super().__init__(engine.reader, port)
        self.engine = engine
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
            item = Tab(self.engine)
            self.tabs[key] = (monotonic(), item)
            return item.state() | dict(model=self.engine.about())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder", type=Path)
    args = p.parse_args(argv)
    if not 0 <= args.port <= 65535:
        p.error("Choose a port number or 0 for a free one")
    with opened(args.device, args.folder) as model, Room(model, args.port) as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
