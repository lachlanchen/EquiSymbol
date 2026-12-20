"""One local visual conversation. Start with typed words, a picture or an EQG stream."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from http.server import ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
from time import monotonic

from .visual_dialogue import exchange, reading, runtime, web, workspace
from .visual_dialogue.workspace import decoded, encoded

UI = Path(__file__).parent / "reading_ui"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/read.js": ("read.js", "text/javascript"),
    "/read.css": ("read.css", "text/css"),
}
LIMIT = 512


def unpack(model, value):
    if isinstance(value, dict) and value.get("kind") == "positioned":
        parts = value.get("value")
        if not isinstance(parts, dict) or set(parts) != reading.PAGE:
            raise ValueError("Keep the glyphs, paper and coordinates together.")
        return reading.restore({k: decoded(v) for k, v in parts.items()})
    if isinstance(value, dict) and value.get("kind") == "glyphs":
        return reading.restore({"glyphs.eqg": decoded(value["value"])})
    return reading.take(workspace.input_value(value), model.detector)


def packet(item):
    assets = item.assets()
    if item.page is None:
        return dict(kind="glyphs", value=encoded(assets["glyphs.eqg"]))
    return dict(kind="positioned", value={k: encoded(v) for k, v in assets.items()})


def preview(item):
    image = item.picture()
    image.thumbnail((1280, 1280))
    locations = None if item.positions is None else [p.box for p in item.positions]
    return dict(
        info=item.inspect(), preview=encoded(reading.png(image)), regions=locations
    )


class Chat:
    """All turns pass through anonymous ink. One reply is available for direct reuse."""

    def __init__(self, model):
        self.model = model
        self.page = None
        self.stream = None
        self.last = None
        self.revision = 0
        self.token = secrets.token_hex(12)

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.stream = self.page = self.last = None

    @property
    def state(self):
        return dict(
            tab=self.token,
            revision=self.revision,
            follow=self.stream is not None and self.stream.history is not None,
            page=self.page is not None,
        )

    def process(self, msg, send):
        if msg.get("tab") != self.token or msg.get("revision") != self.revision:
            raise ValueError("This conversation changed. Open a new conversation.")
        if msg["op"] == "save":
            field = msg["field"]
            if field == "page" and self.page is not None:
                return dict(**self.state, input=packet(self.page))
            if self.last is None:
                raise ValueError("Ask a question first.")
            if field == "question":
                return dict(**self.state, input=packet(self.last.question))
            if field == "answer":
                return dict(
                    **self.state,
                    input=dict(kind="glyphs", value=encoded(self.last.glyphs.payload)),
                )
            if field == "decisions":
                return dict(
                    **self.state,
                    input=dict(
                        kind="glyphs",
                        value=encoded(
                            reading.Carrier.make(
                                reading.lexicon(), self.last.result.answer.raw
                            ).payload
                        ),
                    ),
                )
            raise ValueError("No such stream.")
        if msg["op"] != "ask":
            raise ValueError("Unknown operation.")
        with self.model.lock:
            return self.write(msg, send)

    def write(self, msg, send):
        start = monotonic()
        follow = workspace.flag(msg, "follow")
        sight = workspace.flag(msg, "sight")
        limit = msg.get("limit", 192)
        if not workspace.integer(limit) or not 1 <= limit <= LIMIT:
            raise ValueError("Use 1 to 512 steps.")
        if follow and (msg.get("page") is not None or not self.state["follow"]):
            raise ValueError("Start a new reading to change the page.")
        q = unpack(self.model, msg["question"])
        request, typed = q.question(self.model.proc.tokenizer, sight=sight)
        page = self.page if follow else None
        if msg.get("page") is not None:
            page = unpack(self.model, msg["page"])
        send(
            dict(
                event="reading",
                path="readback" if typed else "vision",
                question=preview(q),
                source=preview(page) if page is not None and not follow else None,
            )
        )
        first = None

        def stroke(i, mark):
            nonlocal first
            if first is None:
                first = monotonic() - start
            # No spelling or vocabulary address is consulted before this event.
            send(
                dict(
                    event="mark",
                    index=i,
                    boundary=mark.boundary,
                    count=len(mark.surface),
                    image=encoded(exchange.preview(mark.surface))
                    if len(mark.surface)
                    else None,
                )
            )

        if follow:
            stream = self.stream
        else:
            stream = self.model.stream(
                None if page is None else page.visual(), reuse=True
            )
        old = stream.history
        try:
            result = stream.write(
                request, typed=typed, limit=limit, follow=follow, before_feedback=stroke
            )
            duration = monotonic() - start
            turn = reading.Turn(q, page, typed, result)
            a = result.answer
            note = dict(
                text=a.text,
                stop=a.stop,
                complete=a.complete,
                count=len(a.feedback),
                cells=len(turn.glyphs.ink),
                preview=encoded(exchange.preview(turn.glyphs.ink)),
                fingerprint=turn.glyphs.ink.fingerprint,
                positions=result.prompt_positions,
                reused=result.reused,
                first_s=first,
                seconds=duration,
            )
            if hasattr(self.model, "decision"):
                note["decision"] = self.model.decision()
        except Exception:
            stream.history = old
            if not follow:
                stream.close()
            raise
        if not follow:
            self.close()
        self.last = turn
        self.stream = stream
        self.page = page
        self.revision += 1
        return dict(**self.state, answer=note)


class Handler(web.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        url = self.path.split("?", 1)[0]
        if url in ("/examples/train-page-0.png", "/examples/train-page-1.png"):
            return super().do_GET()
        if url not in ASSETS:
            return self.begin(404, "text/plain", 0)
        path, mime = ASSETS[url]
        body = (UI / path).read_bytes()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, port, model):
        super().__init__(("127.0.0.1", port), Handler)
        self.model = model
        self.running = threading.Lock()
        self.allowed = {f"{h}:{self.server_port}" for h in ("localhost", "127.0.0.1")}
        self.tabs = OrderedDict()

    def dispatch(self, key, msg, send):
        with self.running:
            for k, (stamp, _) in list(self.tabs.items()):
                if stamp + 1200 < monotonic():
                    self.tabs.pop(k)[1].close()
            if msg["op"] == "hello":
                if key in self.tabs:
                    self.tabs.pop(key)[1].close()
                while len(self.tabs) >= 2:
                    self.tabs.popitem(last=False)[1][1].close()
                active = Chat(self.model)
                self.tabs[key] = monotonic(), active
                return dict(**active.state, model=self.model.about)
            if key not in self.tabs:
                raise ValueError("This tab expired. Start a new conversation.")
            _, active = self.tabs[key]
            if msg["op"] == "leave":
                if msg.get("tab") != active.token:
                    raise ValueError("Unknown tab")
                self.tabs.pop(key)
                active.close()
                return dict(closed=True)
            self.tabs.move_to_end(key)
            try:
                return active.process(msg, send)
            finally:
                self.tabs[key] = monotonic(), active

    def server_close(self):
        super().server_close()
        for _, active in self.tabs.values():
            active.close()
        self.tabs.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8193)
    parser.add_argument("--device", choices=["0", "1", "cpu"], default="cpu")
    parser.add_argument("--model", choices=runtime.ARMS, default="untouched")
    parser.add_argument("--expected")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port from 1024 to 65535")
    with runtime.machine(args.device) as device:
        model = runtime.load(args.model, device=device, expected=args.expected)
        with Room(args.port, model) as server:
            print(f"EquiSymbol · http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
