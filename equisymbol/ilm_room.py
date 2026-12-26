"""One loopback reader. All work stays on the local model."""

from __future__ import annotations

from pathlib import Path
from time import monotonic
from . import evidence_room as previous, reading_desk, sightline_room
from .visual_dialogue import workspace, exchange, reading_edition
from .visual_dialogue.workspace import encoded


def written(answer):
    packet = answer.displayed
    img, boxes = reading_edition.printed(packet)
    return dict(
        stream=encoded(packet.payload),
        png=encoded(img),
        text=answer.text,
        size=len(packet.ink),
        count=len(answer.feedback),
        hash=packet.ink.fingerprint,
        complete=answer.complete,
        stop=answer.stop,
        trace=dict(answer=answer.record(), boxes=boxes),
    )


def pictured(result):
    info, files = result.export()
    detail = dict(trace=info, status=info["status"], title=info["title"])
    if info["title"] is not None:
        detail["title_png"] = encoded(files["title.png"])
    if info["answer"] is None:
        return detail
    ans = info["answer"]
    return detail | dict(
        stream=encoded(files["answer.eqg"]),
        png=encoded(files["answer.png"]),
        sheet=encoded(files["sheet.png"]),
        count=len(result.reply.inputs),
        size=len(result.packet.ink),
        hash=ans["hash"],
        complete=ans["complete"],
        text=ans["text"],
        numbered=ans["numbered"],
        stop=ans["stop"],
        aligned=ans["aligned"],
        route=info["sheet"]["kind"],
    )


def evidence(reply):
    info, files = reply.export()
    data = written(reply.answer)
    data["trace"].update(original=info["trace"])
    return data | dict(
        marked=encoded(files["marked.png"]),
        quote=encoded(files["evidence.png"]),
        selection=encoded(files["evidence.eqg"]),
        notice=info["notice"],
        route="evidence",
    )


class Tab(previous.Tab):
    """Ordinary follow-ups keep a visual history. Other heads use fresh state."""

    def act(self, msg, send):
        if msg["op"] != "write":
            return super().act(msg, send)
        if msg.get("tab") != self.token or msg.get("version") != self.epoch:
            raise ValueError("This page has changed. Open the current one again.")
        permitted = {
            "op",
            "tab",
            "version",
            "input",
            "caption",
            "mode",
            "follow",
            "arm",
            "sight",
            "limit",
            "shelf",
            "labels",
        }
        if set(msg) - permitted or {"input", "caption"} <= msg.keys():
            raise ValueError("Supply one question")
        mode = msg.get("mode", "ask")
        follow = workspace.flag(msg, "follow")
        shelf = workspace.flag(msg, "shelf")
        visual = workspace.flag(msg, "sight")
        arm = msg.get("arm", "original")
        limit = msg.get("limit", 192)
        caption = msg.get("labels", "horizontal")
        page = self.slot["page"]
        if mode not in ("ask", "illustrate", "evidence"):
            raise ValueError("Choose a reading mode")
        if follow and (mode != "ask" or arm != "original"):
            raise ValueError("Use the original conversation for follow-ups")
        if shelf and (mode != "illustrate" or page is not None):
            raise ValueError("Open only one reference")
        if mode == "evidence" and (arm != "ink" or page is None):
            raise ValueError("Open a source and choose the trained evidence reader")
        start = monotonic()
        q = reading_desk.question(self, msg)
        send(dict(event="reading", question=sightline_room.describe(q)))
        first = None

        def report(i, s):
            nonlocal first
            if first is None:
                first = monotonic() - start
            send(
                dict(
                    event="mark",
                    index=i,
                    count=len(s.surface),
                    boundary=s.boundary,
                    png=encoded(exchange.preview(s.surface))
                    if len(s.surface)
                    else None,
                )
            )

        if mode == "illustrate":
            response = self.app.illustrate(
                q,
                page=page,
                shelf=shelf,
                caption=caption,
                arm=arm,
                limit=limit,
                before_feedback=report,
            )
            data = pictured(response)
        elif mode == "evidence":
            data = evidence(self.app.evidence(q, page=page))
        elif arm == "original":
            with self.app._gate.turn(), self.chat.tentative():
                item = self.chat.ask(
                    q,
                    page=None if follow else page,
                    mode="whole",
                    follow=follow,
                    sight=visual,
                    limit=limit,
                    before_feedback=report,
                )
                result = item.reply
                data = written(result.answer)
                data["route"] = item.plan["route"]
                data["trace"].update(
                    method=item.plan,
                    source=result.mode,
                    grids=result.grids,
                    positions=result.turn.result.prompt_positions,
                    reused=result.turn.result.reused,
                )
            self.reply = result
        else:
            result = self.app.write(
                q, page=page, arm=arm, sight=visual, limit=limit, before_feedback=report
            )
            data = written(result.answer)
            data["route"] = "readback" if result.turn.lexical else "vision"
            data["trace"].update(
                source=result.mode,
                grids=result.grids,
                positions=result.turn.result.prompt_positions,
            )
        if mode != "ask" or arm != "original":
            self.chat.close()
            self.reply = None
        self.slot["question"] = q
        self.epoch += 1
        return self.state() | dict(
            answer=dict(
                data, seconds=monotonic() - start, first=first, mode=mode, arm=arm
            )
        )


ASSETS = {
    "/": ("index.html", "text/html"),
    "/reader.css": ("reader.css", "text/css"),
    "/reader.js": ("reader.js", "text/javascript"),
}
UI = Path(__file__).parent / "ilm_ui"


class Handler(previous.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in self.server.allowed:
            return self.begin(403, "text/plain", 0)
        name = self.path.partition("?")[0]
        if name == "/lab":
            body, mime = previous.shell(self.server.app.policy is not None), "text/html"
        elif name in ASSETS:
            key, mime = ASSETS[name]
            body = (UI / key).read_bytes()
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
            item = Tab(self.app)
            self.tabs[key] = (monotonic(), item)
            return item.state() | dict(model=self.app.about)
