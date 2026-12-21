"""Optional illustrated edition of Sightline. The ordinary desk runs without any book."""

from pathlib import Path
from time import monotonic

from . import sightline_room as base
from .visual_dialogue import workspace
from .visual_dialogue.workspace import encoded

HERE = Path(__file__).parent / "catalogue_ui"
FILES = {
    "/library.js": ("library.js", "text/javascript"),
    "/library.css": ("library.css", "text/css"),
}


def shell():
    raw = (base.UI / "index.html").read_text()
    if raw.count("</head>") != 1:
        raise ValueError("Incompatible reading desk")
    return raw.replace(
        "</head>",
        '<link rel="stylesheet" href="/library.css">\n<script defer src="/library.js"></script>\n</head>',
    ).encode()


class Handler(base.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        path = self.path.partition("?")[0]
        if path == "/":
            data, mime = shell(), "text/html"
        elif path in FILES:
            f, mime = FILES[path]
            data = (HERE / f).read_bytes()
        else:
            return super().do_GET()
        self.begin(200, mime, len(data))
        self.wfile.write(data)


def draw(tab, book, msg, send):
    if msg.get("tab") != tab.token or msg.get("version") != tab.epoch:
        raise ValueError("The open reading changed. Start again.")
    if set(msg) - {"tab", "version", "op", "input", "caption"}:
        raise ValueError("A historical sequence uses the question alone")
    if tab.slot["page"] is not None:
        raise ValueError(
            "Close the separate page before consulting the illustrated edition."
        )
    t = monotonic()
    q = (
        base.material(tab.reader, msg["input"])
        if "input" in msg
        else tab.slot["question"]
    )
    if q is None:
        raise ValueError("Ask for the forms of one Chinese character")
    if "caption" in msg:
        more = workspace.input_value(dict(kind="text", value=msg["caption"]))
        obj = base.png(q.picture()) if q.page is not None else q
        q = tab.reader.compose(obj, "\n" + more)
    send(dict(event="reading", question=base.describe(q)))
    # The book worker gets the visual question alone. Neither control flags
    # nor client input can supply a lookup key or an answer sequence.
    result = book.ask(q)
    meta, files = result.export()
    payload = dict(
        record=meta,
        pictures={
            name: encoded(v)
            for name, v in files.items()
            if name.endswith(".png") or name in ("answer.eqg", "title.eqg")
        },
        seconds=monotonic() - t,
    )
    tab.reset()
    tab.slot["question"] = q
    return tab.state() | dict(illustration=payload)


class Room(base.Room):
    """One GPU owner. The edition is opened once and used under the room lock."""

    def __init__(self, reader, edition, port=8198):
        if edition.reader is not reader:
            raise ValueError("The book and desk must share the same reader.")
        self.edition = edition
        super().__init__(reader, port)
        self.RequestHandlerClass = Handler

    def dispatch(self, key, msg, send):
        if msg.get("op") != "drawings":
            return super().dispatch(key, msg, send)
        with self.lock:
            item = self.tabs.get(key)
            if item is None:
                raise ValueError("Start the reading desk first.")
            when, tab = item
            if monotonic() - when > 1200:
                self.tabs.pop(key)
                tab.close()
                raise ValueError("This tab has expired. Start again.")
            self.tabs.move_to_end(key)
            try:
                return draw(tab, self.edition, msg, send)
            finally:
                self.tabs[key] = (monotonic(), tab)
