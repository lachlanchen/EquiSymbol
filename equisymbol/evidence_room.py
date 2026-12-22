"""Local, same-origin reading desk with an additional answer and original crop."""

from __future__ import annotations

from time import monotonic
from . import survey_room as previous
from .visual_dialogue.workspace import encoded


def present(reply):
    info, files = reply.export()
    trace = info["trace"]
    return dict(
        writing=previous.image(files),
        source=previous.image(files, "evidence"),
        marked=encoded(files["marked.png"]),
        question=encoded(files["request.png"]),
        stop=info["stop"],
        complete=info["complete"],
        box=trace["box"],
        text=info["text"],
        notice=info["notice"],
        page=trace["source"],
        changed=trace["changed"],
        mode=info["mode"],
    )


class Tab(previous.Tab):
    def act(self, msg, send):
        if msg["op"] != "evidence":
            return super().act(msg, send)
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("Reopen the current page.")
        if (
            set(msg) - {"op", "tab", "version", "input", "caption"}
            or {"input", "caption"} <= msg.keys()
        ):
            raise ValueError("Supply one question.")
        page = self.slot["page"]
        if page is None:
            raise ValueError("Open a page first.")
        start = monotonic()
        question = previous.desk.desk.question(self, msg)
        reply = self.app.evidence(question, page=page)
        return self.state() | dict(
            evidence=dict(present(reply), seconds=monotonic() - start)
        )


def shell(adaptive):
    template = previous.shell(adaptive)
    if template.count(b"</head>") != 1:
        raise ValueError("Desk assets unavailable")
    return template.replace(
        b"</head>",
        b'<link rel="stylesheet" href="/evidence.css"><script defer src="/evidence.js"></script></head>',
    )


class Handler(previous.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        key = self.path.partition("?")[0]
        if key == "/":
            body, mime = shell(self.server.app.policy is not None), "text/html"
        elif key in ("/evidence.js", "/evidence.css"):
            body = (previous.desk.lab.UI / key[1:]).read_bytes()
            mime = "text/javascript" if key.endswith(".js") else "text/css"
        else:
            return super().do_GET()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(previous.Room):
    def __init__(self, app, port=8198):
        super().__init__(app, port)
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
            tab = Tab(self.app)
            self.tabs[key] = (monotonic(), tab)
            return tab.state() | dict(model=self.app.about)
