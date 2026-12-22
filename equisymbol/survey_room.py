"""Add short and four-way questions to the local reading desk."""

from __future__ import annotations

from hashlib import sha256
from time import monotonic
from . import visual_desk as desk
from .visual_dialogue import reading, ink, survey
from .visual_dialogue.workspace import encoded
from .visual_dialogue.shared_reader import MEASUREMENTS


def image(assets, key="answer"):
    data = assets[key + ".eqg"]
    return dict(
        png=encoded(assets[key + ".png"]),
        stream=encoded(data),
        digest=sha256(data).hexdigest(),
    )


def present(reply):
    info, files = reply.export()
    out = image(files)
    out["question"] = encoded(files.get("request.png", files["question.png"]))
    out["source"] = ink.visual_hash(reply.source.picture())
    if isinstance(reply, survey.Response):
        choice = reply.trace["choice"]
        out.update(
            view=reply.view,
            decision=survey.timing_free(choice),
            stop=reply.answer.stop,
            complete=reply.answer.complete,
            others=[
                dict(image(files, k + "/answer"), view=k, stop=v.stop)
                for k, v in reply.answers.items()
                if k != reply.final
            ],
        )
        if "detail.eqg" in files:
            out.update(detail=image(files, "detail"), bounds=reply.trace["crop"])
    else:
        out.update(
            view=info["method"],
            index=reply.index,
            command=image(files, "command"),
            sheet=encoded(files["sheet-0.png"]) if "sheet-0.png" in files else None,
            scores=info["scores"],
        )
    return out


class Tab(desk.Tab):
    def act(self, msg, send):
        if msg["op"] != "survey":
            return super().act(msg, send)
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("Reopen the current page.")
        if (
            set(msg) - {"op", "tab", "version", "input", "caption", "view", "options"}
            or {"input", "caption"} <= msg.keys()
        ):
            raise ValueError("Check the reading request.")
        page = self.slot["page"]
        if page is None:
            raise ValueError("Open a page first.")
        start = monotonic()
        q = desk.desk.question(self, msg)
        mode = msg.get("view")
        if mode in survey.VIEWS and "options" not in msg:
            reply = self.app.short(q, page=page, view=mode)
        elif mode in MEASUREMENTS:
            labels = msg.get("options")
            if (
                not isinstance(labels, list)
                or len(labels) != 4
                or not all(
                    isinstance(s, str) and s.strip() and len(s) <= 180 for s in labels
                )
            ):
                raise ValueError("Supply four short, nonempty options.")
            reply = self.app.select(
                q, page=page, method=mode, options=[reading.take(x) for x in labels]
            )
        else:
            raise ValueError("Unknown visual presentation")
        result = present(reply)
        return self.state() | {"survey": dict(result, seconds=monotonic() - start)}


def shell(adaptive):
    template = desk.shell()
    action = b"yes" if adaptive else b"no"
    replacement = (
        b'<link rel="stylesheet" href="/survey.css">'
        b'<script defer src="/survey.js" data-policy="' + action + b'"></script></head>'
    )
    if template.count(b"</head>") != 1:
        raise ValueError("Desk assets unavailable")
    return template.replace(b"</head>", replacement)


class Handler(desk.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        key = self.path.partition("?")[0]
        if key == "/":
            body, mime = shell(self.server.app.policy is not None), "text/html"
        elif key in ("/survey.js", "/survey.css"):
            body = (desk.lab.UI / key[1:]).read_bytes()
            mime = "text/javascript" if key.endswith(".js") else "text/css"
        else:
            return super().do_GET()
        self.begin(200, mime, len(body))
        self.wfile.write(body)


class Room(desk.Room):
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
