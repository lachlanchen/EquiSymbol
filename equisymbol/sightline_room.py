"""Local, bilingual visual conversation with editable source and answer streams."""

from collections import OrderedDict
from http.server import ThreadingHTTPServer
from pathlib import Path
import argparse
import secrets
import threading
from time import monotonic

from radial.stream_folio import Glyph, png
from . import reading_room as common, sightline
from .visual_dialogue import (
    exchange,
    ink,
    reading,
    sightline_session as live,
    web,
    workspace,
)
from .visual_dialogue.workspace import decoded, encoded

UI = Path(__file__).parent / "sightline_ui"
FILES = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def material(reader, data):
    if data.get("kind") in ("glyphs", "positioned"):
        return common.unpack(reader, data)
    if data.get("kind") == "sequence":
        parts = data["value"]
        if not isinstance(parts, list) or not 1 <= len(parts) <= 17:
            raise ValueError("Use up to eight pictures interleaved with words.")
        return reader.compose(*[workspace.input_value(q) for q in parts])
    return reader.inspect(workspace.input_value(data))


def describe(item):
    if item is None:
        return None
    return common.preview(item) | dict(n=len(item.glyphs), hash=item.glyphs.fingerprint)


def replacement(source, value):
    if value["kind"] == "image":
        return Glyph.from_image(ink.photo(decoded(value["value"])))
    if value["kind"] == "text" and isinstance(value["value"], str):
        word = value["value"]
        if source.page is None and len(word) == 1 and word.strip():
            return reading.spelled(word).cells[0]
        if source.page is not None and 1 <= len(word) <= 64:
            return Glyph.from_image(ink.snapshot(word))
    raise ValueError(
        "Use one character in a strip, a short word on paper, or a picture."
    )


class Tab:
    def __init__(self, reader):
        self.reader = reader
        self.chat = live.Dialogue(reader)
        self.slot = dict(page=None, question=None)
        self.token = secrets.token_hex(16)
        self.epoch = 0
        self.reply = None

    def reset(self):
        self.epoch += 1
        self.reply = None
        self.chat.close()

    def close(self):
        self.reset()
        self.slot.clear()

    def state(self):
        return dict(
            tab=self.token,
            version=self.epoch,
            follow=self.chat.history is not None,
            page=self.slot["page"] is not None,
            question=self.slot["question"] is not None,
        )

    def replace(self, field, item):
        view = describe(item)
        self.slot[field] = item
        self.reset()
        return self.state() | dict(view=view, field=field)

    def store(self, field):
        if field in self.slot and self.slot[field] is not None:
            return common.packet(self.slot[field])
        if self.reply is not None and field in ("answer", "decisions", "region"):
            if field == "region" and self.reply.gaze is not None:
                payload = self.reply.gaze.glyph.payload
            elif field == "decisions":
                payload = reading.Carrier.make(
                    reading.lexicon(), self.reply.answer.raw
                ).payload
            elif field == "answer":
                payload = self.reply.answer.displayed.payload
            else:
                raise ValueError("No selected region.")
            return dict(kind="glyphs", value=encoded(payload))
        raise ValueError("This stream is empty.")

    def act(self, msg, send):
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("The open reading changed. Start again.")
        op = msg["op"]
        field = msg.get("field")
        if op == "save":
            return self.state() | dict(input=self.store(field))
        if op == "ask":
            return self.read(msg, send)
        if field not in self.slot:
            raise ValueError("Choose a page or question.")
        if op == "put":
            return self.replace(field, material(self.reader, msg["input"]))
        if op == "clear":
            return self.replace(field, None)
        if op in ("inspect", "edit", "select"):
            index = msg["index"]
            item = self.slot[field]
            if (
                item is None
                or not workspace.integer(index)
                or not 0 <= index < len(item.glyphs)
            ):
                raise ValueError("Choose a visible mark.")
            glyph = item.glyphs.cells[index]
            if op == "select":
                return self.state() | dict(
                    input=dict(kind="image", value=encoded(png(glyph.original())))
                )
            if op == "inspect":
                return self.state() | dict(
                    image=encoded(png(glyph.original())),
                    size=[glyph.width, glyph.height],
                )
            return self.replace(
                field, item.replace(index, replacement(item, msg["input"]))
            )
        raise ValueError("Unknown action.")

    def read(self, msg, send):
        start = monotonic()
        follow = workspace.flag(msg, "follow")
        sight = workspace.flag(msg, "sight")
        document = workspace.flag(msg, "document")
        q = (
            material(self.reader, msg["input"])
            if "input" in msg
            else self.slot["question"]
        )
        source = self.slot["page"]
        if q is None:
            raise ValueError("Enter a question or open its glyphs.")
        if "caption" in msg:
            caption = workspace.input_value(dict(kind="text", value=msg["caption"]))
            # A page becomes one foreign rectangle when it occurs inside
            # a request. Keep its full pixels until projection.
            obj = png(q.picture()) if q.page is not None else q
            q = self.reader.compose(obj, "\n" + caption)
        if follow and (document or self.chat.history is None):
            raise ValueError("Begin a new reading to use that mode.")
        view = msg.get("view", "whole")
        if view not in self.reader.about["views"]:
            raise ValueError("Unavailable viewing policy.")
        first = None
        send(dict(event="reading", question=describe(q)))

        def stroke(i, a):
            nonlocal first
            if first is None:
                first = monotonic() - start
            send(
                dict(
                    event="mark",
                    index=i,
                    count=len(a.surface),
                    boundary=a.boundary,
                    png=encoded(exchange.preview(a.surface))
                    if len(a.surface)
                    else None,
                )
            )

        # Keep earlier history intact if assembly, reading or export fails.
        old = self.chat.history, self.chat.page
        try:
            if document:
                out = self.reader.read(
                    q,
                    page=source,
                    document=True,
                    mode=view,
                    sight=False,
                    before_feedback=stroke,
                )
                path = "document"
                self.chat.close()
            else:
                packet = self.chat.ask(
                    q,
                    page=None if follow else source,
                    follow=follow,
                    sight=sight,
                    mode=view,
                    limit=msg.get("limit", 192),
                    before_feedback=stroke,
                )
                out = packet.reply
                path = packet.plan["route"]
            a = out.answer
            result = out.turn.result
            seconds = monotonic() - start
            note = dict(
                text=a.text,
                stop=a.stop,
                complete=a.complete,
                path=path,
                view=out.mode,
                stream=encoded(a.displayed.payload),
                png=encoded(exchange.preview(a.displayed.ink)),
                raw=a.raw.fingerprint,
                hash=a.displayed.ink.fingerprint,
                grids=out.grids,
                positions=result.prompt_positions,
                reused=result.reused,
                count=len(a.feedback),
                size=len(a.displayed.ink),
                first=first,
                seconds=seconds,
            )
            if out.gaze is not None:
                note.update(
                    region=encoded(png(out.gaze.crop)), box=out.gaze.view["box"]
                )
        except BaseException:
            self.chat.history, self.chat.page = old
            raise
        self.reply = out
        self.slot["question"] = q
        self.epoch += 1
        return self.state() | dict(answer=note)


class Handler(web.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name not in FILES:
            return self.begin(404, "text/plain", 0)
        file, mime = FILES[name]
        body = (UI / file).read_bytes()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, reader, port=8198):
        super().__init__(("127.0.0.1", port), Handler)
        self.allowed = {f"{h}:{self.server_port}" for h in ("127.0.0.1", "localhost")}
        self.reader = reader
        self.lock = threading.Lock()
        self.tabs = OrderedDict()

    def dispatch(self, key, msg, send):
        with self.lock:
            for k, (stamp, t) in list(self.tabs.items()):
                if monotonic() - stamp > 1200:
                    self.tabs.pop(k)[1].close()
            if msg["op"] == "hello":
                if key in self.tabs:
                    self.tabs.pop(key)[1].close()
                while len(self.tabs) >= 2:
                    self.tabs.popitem(last=False)[1][1].close()
                tab = Tab(self.reader)
                self.tabs[key] = monotonic(), tab
                return tab.state() | dict(model=self.reader.about)
            if key not in self.tabs:
                raise ValueError("This tab has expired. Start again.")
            _, tab = self.tabs[key]
            if msg["op"] == "leave":
                if tab.token == msg.get("tab"):
                    self.tabs.pop(key)
                    tab.close()
                return dict(closed=True)
            self.tabs.move_to_end(key)
            try:
                return tab.act(msg, send)
            finally:
                self.tabs[key] = monotonic(), tab

    def server_close(self):
        super().server_close()
        for _, tab in self.tabs.values():
            tab.close()
        self.tabs.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8198)
    ap.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    ap.add_argument("--folder")
    args = ap.parse_args()
    with sightline.opened(args.device, args.folder) as reader, Room(
        reader, args.port
    ) as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
