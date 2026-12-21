"""Inspect an optional document reader in the existing local conversation."""

from __future__ import annotations

from threading import RLock
from time import monotonic

from . import stream_room
from .reading_room import UI, encoded, packet
from .visual_dialogue import page_path, reading


def describe(stream, answer):
    """Return the same distribution used to compute each new decision."""
    from radial.ilm.tokens import partner_bytes

    trail = stream.trail
    page = stream.source
    if page is None or trail is None:
        return None
    if len(answer.feedback) != len(trail.weights) or page.hash != trail.rgb:
        raise ArithmeticError("Incomplete trace")
    table = partner_bytes()
    labels = []
    for code, st in zip(answer.feedback, answer.decisions, strict=True):
        if st.boundary == "word":
            piece = table.words[code]
            labels.append(piece.decode("utf-8", "backslashreplace"))
        else:
            labels.append(None)
    preview = page.picture.copy()
    preview.thumbnail((1440, 1440))
    return dict(
        rgb=trail.rgb,
        size=trail.size,
        grid=trail.grid,
        digest=trail.digest,
        weights=encoded(trail.weights.tobytes()),
        preview=encoded(reading.png(preview)),
        labels=labels,
        boxes=[trail.box(i) for i in range(len(labels))],
    )


class Handler(stream_room.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        f = self.path.split("?", 1)[0]
        if f not in ("/read.js", "/read.css"):
            return super().do_GET()
        ext = f.split(".")[-1]
        content = (
            (UI / f[1:]).read_bytes() + b"\n" + (UI / ("trail." + ext)).read_bytes()
        )
        self.begin(200, "text/javascript" if ext == "js" else "text/css", len(content))
        self.wfile.write(content)


class JointFirstTurn:
    """Process the first page and question together. Cache the completed turn.

    The library prefills one request. Splitting off a page prefix in the
    browser can change rounding and ties even for the same visible input.
    A conversation opens the page once and reuses the complete history.
    """

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def stream(self, page=None, *, reuse=True):
        session = self._model.stream(page, reuse=False)
        session.reuse = reuse
        return session


class Room(stream_room.Room):
    """The browser can ask for a step. Only the session owns its coordinates."""

    def __init__(self, port, reader):
        super().__init__(port, reader)
        self.model = JointFirstTurn(reader.model)
        self.running = RLock()
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        op = msg["op"]
        with self.running:
            if op == "cut":
                if key not in self.tabs:
                    raise ValueError("Start a conversation first")
                stamp, chat = self.tabs[key]
                s = chat.stream
                if (
                    stamp + 1200 < monotonic()
                    or msg.get("tab") != chat.token
                    or msg.get("revision") != chat.revision
                    or not isinstance(s, page_path.Session)
                    or s.trail is None
                    or s.trail.digest != msg.get("digest")
                ):
                    raise ValueError("Choose a step from the current reply")
                part = s.trail.cut(
                    s.source.picture, msg.get("step"), pad=msg.get("pad", 0)
                )
                return dict(**chat.state, input=packet(part))
            out = super().dispatch(key, msg, send)
            if op == "ask":
                _, chat = self.tabs[key]
                if isinstance(chat.stream, page_path.Session):
                    trail = describe(chat.stream, chat.last.result.answer)
                    if trail is not None:
                        out["answer"]["trail"] = trail
            return out
