"""Read a book already opened on the workstation. No paths arrive over HTTP."""

from __future__ import annotations
from time import monotonic
from . import ilm_memory as desk


def find(search, tab, msg):
    if msg.get("tab") != tab.token or msg.get("version") != tab.epoch:
        raise ValueError("This tab changed. Start again.")
    if (
        set(msg) - {"op", "tab", "version", "caption", "input"}
        or {"input", "caption"} <= msg.keys()
    ):
        raise ValueError("Ask one question about the open book")
    q = desk.ui.reading_desk.question(tab, msg)
    meta, files = search.select(q)
    # Reuse the ordinary camera, turn invalidation and preview. Bind the
    # page as pixels only. Neither page number nor ranking reaches the writer.
    source = tab.reader.inspect(files["source.png"])
    view = tab.replace("page", source)
    return view | dict(search=meta, question_ink=desk.ui.encoded(files["search.png"]))


def scripts():
    raw = desk.scripts().decode()
    edits = [
        (
            "  out.replaceChildren(top);",
            "  out.replaceChildren(top);\n  attachSearch(out, data);",
        ),
        (
            "  ui.model = d.model;",
            "  ui.model = d.model;\n  bookSize(ui.model.document);",
        ),
        (
            'ui.zh = navigator.language.toLowerCase().startsWith("zh");',
            (desk.ui.UI / "volume.js").read_text()
            + '\nui.zh = navigator.language.toLowerCase().startsWith("zh");',
        ),
    ]
    for a, b in edits:
        if raw.count(a) != 1:
            raise RuntimeError("Incompatible reader version")
        raw = raw.replace(a, b)
    return raw.encode()


def style():
    return b"\n".join(
        (desk.ui.UI / k).read_bytes() for k in ("reader.css", "tray.css", "volume.css")
    )


class Handler(desk.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name == "/reader.js":
            data, mime = scripts(), "text/javascript"
        elif name == "/reader.css":
            data, mime = style(), "text/css"
        else:
            return super().do_GET()
        self.begin(200, mime, len(data))
        self.wfile.write(data)


class Room(desk.Room):
    def __init__(self, extras, search, port=8198):
        if extras.app is not search.app:
            raise ValueError("Search and reading must use one visual stack")
        super().__init__(extras, port)
        self.RequestHandlerClass = Handler
        self.search = search

    def dispatch(self, key, msg, send):
        if msg["op"] == "find":
            with self.lock:
                now = monotonic()
                if key not in self.tabs or now - self.tabs[key][0] > 1200:
                    if key in self.tabs:
                        self.tabs.pop(key)[1].close()
                    raise ValueError("Start a new chat")
                tab = self.tabs[key][1]
                self.tabs.move_to_end(key)
                result = find(self.search, tab, msg)
                self.tabs[key] = (monotonic(), tab)
                return result
        result = super().dispatch(key, msg, send)
        if msg["op"] == "hello":
            base = result["model"]
            c = dict(base["components"], page_search=self.search.net.W.numel())
            result["model"] = dict(
                base,
                document=dict(
                    pages=len(self.search.pages),
                    bytes=sum(p.codes.nbytes for p in self.search.pages),
                ),
                components=c,
                parameters=sum(c.values()),
            )
        return result


def serve(app, search, port, compiled=False):
    w = desk.Writers(app)
    if compiled:
        from .compiled_ink import Compiled

        w = Compiled(w)
    with Room(w, search, port) as room:
        print(
            f"Ready, {len(search.pages)} pages\nhttp://127.0.0.1:{room.server_port}/",
            flush=True,
        )
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass
