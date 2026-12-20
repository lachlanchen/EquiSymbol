"""One conversational interface for user text, token IDs, glyphs and pictures."""

from __future__ import annotations
from pathlib import Path
from time import monotonic

from . import book_chat, reading_room as ui
from .visual_dialogue import (
    exchange,
    intake,
    photograph,
    perception,
    reading,
    workspace,
)

ASSETS = Path(__file__).with_name("interleaved_ui")


def compose(parts, proc=None):
    """Make one anonymous, recoverable question before inspecting it."""
    if not isinstance(parts, list) or not 1 <= len(parts) <= 32:
        raise ValueError("Supply one to 32 pieces.")
    blocks = []
    for part in parts:
        if not isinstance(part, dict) or set(part) != {"kind", "value"}:
            raise ValueError("Invalid stream section.")
        if part["kind"] == "text":
            value = part["value"]
            if not isinstance(value, str):
                raise ValueError("A text section must be a string.")
        elif part["kind"] == "glyphs":
            value = reading.opaque(ui.decoded(part["value"]))
        elif part["kind"] in ("image", "tokens"):
            value = workspace.input_value(part)
        else:
            raise ValueError("Insert a picture, text, token list or EQG strip.")
        blocks.append(value)
    return intake.splice(proc, *blocks)


def sheet(observation):
    """Report layout guesses separately from editable character and word images."""
    layer = observation.inspection
    rec = dict(
        seconds=observation.elapsed,
        reason=observation.reason,
        cells=len(observation.cuts.glyphs) if observation.cuts else 0,
    )
    if layer:
        scan = layer.capture
        image = scan.plane.copy()
        image.thumbnail((1280, 1280))
        rec.update(
            preview=ui.encoded(reading.png(image)),
            info=dict(size=scan.plane.size),
            regions=[c.box for c in scan.folio.cells if c.box is not None],
            coverage=scan.fraction,
            proposed=layer.marks.spelling() if layer.marks else None,
        )
    return rec


class Chat(ui.Chat):
    """Keep a single history across image, mixed and textual turns."""

    def __init__(self, model, camera=None):
        super().__init__(model)
        self.camera = camera

    def process(self, msg, send):
        if msg.get("op") in ("thumbnails", "excerpt"):
            from .visual_dialogue import mark_range

            return mark_range.request(self, msg)
        if msg.get("op") == "save" and msg.get("field") in (
            "page-crops",
            "question-crops",
            "page-proposed",
            "question-proposed",
        ):
            if msg.get("tab") != self.token or msg.get("revision") != self.revision:
                raise ValueError("This conversation changed. Start a new turn.")
            key, kind = msg["field"].split("-")
            observation = self.last.optics.get(key) if self.last else None
            if observation is None:
                raise ValueError("No such picture in this turn.")
            item = observation.cuts if kind == "crops" else observation.marks
            if item is None:
                raise ValueError("This picture has no such strip.")
            return dict(**self.state, input=ui.packet(item))
        return super().process(msg, send)

    def unpack(self, item, *, page=False):
        if isinstance(item, dict) and item.get("kind") == "image":
            return photograph.take(
                workspace.input_value(item), self.model, self.camera, page=page
            )
        return ui.unpack(self.model, item)

    def write(self, msg, send):
        start = monotonic()
        follow = workspace.flag(msg, "follow")
        sight = workspace.flag(msg, "sight")
        limit = msg.get("limit", 192)
        if not workspace.integer(limit) or not 1 <= limit <= ui.LIMIT:
            raise ValueError("Use 1 to 512 steps.")
        if follow and (msg.get("page") is not None or not self.state["follow"]):
            raise ValueError("Start a new conversation to change the page.")
        item = msg["question"]
        q = (
            compose(item["value"], self.model.proc)
            if isinstance(item, dict) and item.get("kind") == "sequence"
            else self.unpack(item)
        )
        page = self.page if follow else None
        if msg.get("page") is not None:
            page = self.unpack(msg["page"], page=True)
        scene = perception.look(self.camera, q, page, follow=follow, sight=sight)
        first = None
        typed = not sight and q.lexical(self.model.proc.tokenizer) is not None
        send(
            dict(
                event="reading",
                path="readback" if typed else "vision",
                question=ui.preview(q),
                source=ui.preview(page) if page is not None and not follow else None,
            )
        )

        def stroke(i, mark):
            nonlocal first
            if first is None:
                first = monotonic() - start
            send(
                dict(
                    event="mark",
                    index=i,
                    boundary=mark.boundary,
                    count=len(mark.surface),
                    image=ui.encoded(exchange.preview(mark.surface))
                    if len(mark.surface)
                    else None,
                )
            )

        stream = (
            self.stream
            if follow
            else self.model.stream(None if page is None else page.visual(), reuse=True)
        )
        previous = stream.history
        try:
            turn, view = scene.write(stream, limit=limit, before_feedback=stroke)
            result = turn.result
            a = result.answer
            note = dict(
                text=a.text,
                stop=a.stop,
                complete=a.complete,
                count=len(a.feedback),
                cells=len(turn.glyphs.ink),
                preview=ui.encoded(exchange.preview(turn.glyphs.ink)),
                fingerprint=turn.glyphs.ink.fingerprint,
                positions=result.prompt_positions,
                reused=result.reused,
                first_s=first,
                seconds=monotonic() - start,
                view=view,
            )
            if turn.optics:
                note["optics"] = {k: sheet(v) for k, v in turn.optics.items()}
            if hasattr(self.model, "decision"):
                note["decision"] = self.model.decision()
        except BaseException:
            stream.history = previous
            if not follow:
                stream.close()
            raise
        if not follow:
            self.close()
        self.page, self.stream, self.last = page, stream, turn
        self.revision += 1
        return dict(**self.state, answer=note)


class Handler(ui.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        path = self.path.split("?", 1)[0]
        if path == "/":
            additions = b'<link rel="stylesheet" href="/insert.css"><script src="/insert.js" defer></script>'
            if self.server.books is not None:
                additions = (
                    b'<link rel="stylesheet" href="/books.css"><script src="/books.js" defer></script>'
                    + additions
                )
            data = (
                (ui.UI / "index.html")
                .read_bytes()
                .replace(b"</head>", additions + b"</head>", 1)
            )
            mime = "text/html"
        elif path in ("/insert.js", "/insert.css"):
            mime = "text/css" if path.endswith(".css") else "text/javascript"
            ext = path.split(".")[-1]
            data = (
                (ASSETS / path[1:]).read_bytes()
                + b"\n"
                + (ASSETS / ("strips." + ext)).read_bytes()
            )
        elif self.server.books is not None and path in ("/books.css", "/books.js"):
            mime = "text/css" if path.endswith(".css") else "text/javascript"
            data = (book_chat.UI / path[1:]).read_bytes()
        else:
            return super().do_GET()
        self.begin(200, mime, len(data))
        self.wfile.write(data)


class Room(book_chat.Room):
    def __init__(self, port, reader):
        ui.Room.__init__(self, port, reader.model)
        self.RequestHandlerClass = Handler
        self.books = reader.books
        self.camera = getattr(reader, "camera", None)

    def dispatch(self, key, msg, send):
        if msg["op"] == "hello":
            with self.running:
                if key in self.tabs:
                    self.tabs.pop(key)[1].close()
                while len(self.tabs) >= 2:
                    self.tabs.popitem(last=False)[1][1].close()
                active = Chat(self.model, self.camera)
                self.tabs[key] = monotonic(), active
                return dict(**active.state, model=self.model.about)
        if msg["op"] == "consult" and self.books is None:
            raise ValueError("No collection was opened.")
        return super().dispatch(key, msg, send)
