"""Enable visual answers within the existing book conversation and its input controls."""

from __future__ import annotations
from time import monotonic
from threading import RLock

from . import book_chat, stream_room
from .stream_room import ui


def present(turn):
    record, files = turn.export()
    return dict(
        status=record["status"],
        stop=record["stop"],
        title=record.get("title"),
        proposed=record["proposed"],
        seconds=turn.seconds,
        request=ui.packet(turn.question),
        preview=ui.encoded(files["question.png"]),
        direction=record["decision"]["reverse"],
        weights=record["decision"]["probabilities"],
        explicit=turn.operation == "explicit",
        page=ui.encoded(files["entry.png"]) if "entry.png" in files else None,
        answer=dict(kind="glyphs", value=ui.encoded(files["answer.eqg"]))
        if turn.glyphs is not None
        else None,
        forms=[
            dict(
                row=row["row"],
                box=row["box"],
                label=row["label"],
                image=ui.encoded(files[row["original"]]),
                credit=[
                    {
                        k: str(a[k])
                        for k in ("title", "source", "location", "stage", "id")
                        if k in a
                    }
                    for a in row["credits"]
                ],
            )
            for row in record["rows"]
        ],
    )


class Handler(stream_room.Handler):
    def do_GET(self):
        if self.path.split("?", 1)[0] != "/books.js":
            return super().do_GET()
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        # Only the book script gains a presentation for an unspelled answer.
        mode = self.server.forms.operation
        if mode not in ("explicit", "auto"):
            raise ValueError("Unsupported action")
        data = b"\n".join(
            [
                (book_chat.UI / "books.js").read_bytes(),
                (book_chat.UI / "forms.js").read_bytes(),
                b"installDrawingView("
                + (b"true" if mode == "explicit" else b"false")
                + b");",
            ]
        )
        self.begin(200, "text/javascript", len(data))
        self.wfile.write(data)


class Room(stream_room.Room):
    """Keep the same ordinary reader when no drawing action is selected."""

    def __init__(self, port, forms):
        super().__init__(port, forms.reader)
        self.forms = forms
        self.running = RLock()
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        op = msg["op"]
        if op == "draw" and self.forms.operation != "explicit":
            raise ValueError("Explicit drawing is not enabled")
        if op != ("consult" if self.forms.operation == "auto" else "draw"):
            return super().dispatch(key, msg, send)
        with self.running:
            now = monotonic()
            if key not in self.tabs:
                raise ValueError("Start a conversation first")
            stamp, chat = self.tabs[key]
            if (
                stamp + 1200 < now
                or msg.get("tab") != chat.token
                or msg.get("revision") != chat.revision
            ):
                raise ValueError("This conversation changed. Please reopen it.")
            if msg.get("page") is not None or msg.get("follow"):
                raise ValueError("Use Send for attached pages or follow-up questions")
            question = ui.unpack(self.model, msg["question"])
            turn = self.forms.interpret(question)
            if turn is None:
                return super().dispatch(key, msg, send)
            item = present(turn)
            chat.close()
            chat.revision += 1
            self.tabs[key] = monotonic(), chat
            self.tabs.move_to_end(key)
            # All transferable ink is included. Never silently use older text history.
            return dict(**chat.state, drawing=item)
