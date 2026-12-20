"""Show the original operational checks in the local reader, including wrong replies."""

from base64 import b64decode
import json
import sys
from threading import Thread
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright
import torch

from equisymbol import page_room, reading as api
from equisymbol.visual_dialogue import exchange, mixed, reading
from radial.ilm.tokens import vocabulary
from research.public_reader import screen
from . import serve, machine
from .study import R, W, M, c, receipt, start, publish

OUT = W / "visit"
QUESTION = "How many lamps did the depot issue on Friday?"
PAGES = (
    "On Tuesday the depot issued 38 helmets and 71 lamps. On Friday it issued 26 helmets and 54 lamps.",
    "On Tuesday the depot issued 38 helmets and 54 lamps. On Friday it issued 26 helmets and 71 lamps.",
)


def direct(reader, turn):
    paper = None if turn.page is None else turn.page.visual()
    with reader.model.stream(paper, reuse=False) as stream:
        reply, plan = mixed.write(stream, turn.question, limit=192)
        return reply.answer, getattr(stream, "trail", None)


class Screen(screen.Session):
    def __init__(self, tab, server, out, reader, base):
        self.tab, self.server, self.out = tab, server, out
        self.reader, self.base = reader, base
        self.rows = {}
        self.errors = []
        tab.on("pageerror", lambda err: self.errors.append(str(err)))
        tab.set_default_timeout(120000)
        self.events = []
        log = self.events

        class Handler(page_room.Handler):
            def send(self, ev):
                log.append(ev)
                return super().send(ev)

        server.RequestHandlerClass = Handler
        tab.goto(f"http://127.0.0.1:{server.server_port}/?lang=en")
        self.ready()

    def enter(self, body):
        self.tab.click("#typePage")
        self.tab.fill("#pageText", body)
        self.tab.click("#usePageText")
        self.tab.locator("#pageTag").wait_for()

    def turn(self, name, q=None):
        tab = self.tab
        if q is not None:
            tab.fill("#question", q)
        self.events.clear()
        n = tab.locator(".turn").count()
        tab.click("#send")
        card = tab.locator(".turn").nth(n)
        strip = card.locator("img.strip").first
        strip.or_(tab.locator("#error:not(:empty)")).first.wait_for()
        self.ready()
        ev = self.events.copy()
        assert ev[0]["event"] == "reading" and ev[-1]["event"] == "done"
        a = ev[-1]["answer"]
        assert len(self.server.tabs) == 1
        chat = next(iter(self.server.tabs.values()))[1]
        turn = chat.last
        doc, files = turn.export(self.server.model)
        actual = turn.result.answer
        assert (
            doc["text"] == a["text"]
            and doc["stop"] == a["stop"]
            and a["count"] == len(ev) - 2
        )
        assert (
            b64decode(strip.get_attribute("src").split(",")[-1]) == files["answer.png"]
        )
        for j, (v, d) in enumerate(zip(ev[1:-1], actual.decisions, strict=True)):
            assert (v["event"], v["index"], v["boundary"], v["count"]) == (
                "mark",
                j,
                d.boundary,
                len(d.surface),
            )
            if v["count"]:
                assert b64decode(v["image"]) == exchange.preview(d.surface)
        if a["cells"]:
            answer = self.download(
                "Save answer · EQG", name + "-saved.eqg"
            ).read_bytes()
            assert (
                reading.opaque(answer) == turn.glyphs.ink
                and answer == files["answer.eqg"]
            )
        guess, path = direct(self.reader, turn)
        checks = dict(
            pieces=actual.record() == guess.record(),
            visible=turn.glyphs.payload == guess.displayed.payload,
        )
        if turn.page is None:
            orig, none = direct(self.base, turn)
            checks["unchanged"] = orig.record() == actual.record() and none is None
        if turn.page is not None and self.base is not self.reader:
            trail = chat.stream.trail
            trace = a["trail"]
            raw = b64decode(trace["weights"])
            assert trace["rgb"] == chat.stream.source.hash and trace[
                "digest"
            ] == trail.digest == c.digest(raw)
            assert len(trace["boxes"]) == len(actual.feedback)
            assert trace["boxes"] == [trail.box(j) for j in range(len(actual.feedback))]
            checks["grid"] = path.digest == trail.digest and path.rgb == trail.rgb
            card.locator(".sight-trail canvas[width][height]").wait_for(timeout=5000)
            if a["cells"]:
                piece = self.download(
                    "Save region · EQG", name + "-region.eqg"
                ).read_bytes()
                checks["opaque"] = (
                    reading.opaque(piece)
                    == trail.cut(chat.stream.source.picture, 0).glyphs
                )
                files["region.eqg"] = piece
            files["trail.f32"] = raw
            files["trail.json"] = c.orjson.dumps(
                {k: v for k, v in trace.items() if k not in ("preview", "weights")}
            )
        else:
            checks["no_extra_path"] = path is None and not a.get("trail")
        doc["files"] = {k: c.digest(v) for k, v in files.items()}
        exchange.save(self.out / name, doc, files)
        tab.evaluate("document.fonts.ready.then(()=>true)")
        tab.screenshot(path=self.out / (name + ".png"), full_page=True)
        self.rows[name] = dict(
            text=a["text"],
            stop=a["stop"],
            cells=a["cells"],
            steps=a["count"],
            seconds=a["seconds"],
            first=a["first_s"],
            route=a["view"]["route"],
            checks=checks,
            files=doc["files"],
        )
        print(name, a["stop"], a["count"], checks, flush=True)
        return turn

    def run(self):
        original = self.turn("translation", screen.EN)
        if len(original.glyphs.ink):
            self.click("Use as page")
            self.tab.locator("#pageTag").wait_for()
            check = self.turn("again", "What time is mentioned on the page?")
            assert check.page.glyphs == original.glyphs.ink
        for j, body in enumerate(PAGES):
            self.reset()
            self.enter(body)
            result = self.turn(f"printed-{j}", QUESTION)
            assert result.page.spelling() == body
        req = self.download("Save question", "question.eqg")
        token = self.out / "tokens.json"
        token.write_text(
            json.dumps(dict(vocabulary="native", ids=vocabulary().encode(QUESTION)))
        )
        for key, source in (("glyphs", req), ("tokens", token)):
            self.reset()
            self.enter(PAGES[-1])
            self.upload("question", source)
            replay = self.turn(key)
            assert replay.question == result.question
            self.rows[key]["checks"]["repeat"] = (
                result.result.answer.record() == replay.result.answer.record()
            )
        for i in range(2):
            for j in range(2):
                self.reset()
                self.upload("page", screen.SAMPLE / f"train-page-{i}.png")
                self.upload("question", screen.SAMPLE / f"train-question-{j}.jpg")
                self.turn(f"travel-{i}-{j}")
        self.reset()
        self.tab.click("#twoNotes")
        self.tab.locator("#reversePictures:enabled").wait_for()
        self.turn("inline")
        assert self.rows["inline"]["route"] == "inline"
        self.ready()
        return self.rows


def exercise(reader, base, out):
    with page_room.Room(0, reader) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with sync_playwright() as app:
                browser = app.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = browser.new_page(
                        viewport=dict(width=1120, height=880), accept_downloads=True
                    )
                    return Screen(tab, server, out, reader, base).run()
                finally:
                    browser.close()
        finally:
            server.shutdown()
            thread.join()


def run(pin):
    tick = start("browser", budget=20)
    if OUT.exists():
        raise FileExistsError(OUT)
    verdict = receipt("individual-result", pin)
    solo = receipt("individual", verdict["individual"])
    a, weights, _, _ = serve.selection(solo["sight"], solo["protocol"])
    if (
        verdict["released"] != (a if verdict["passed"] else None)
        or a != solo["selected"]
        or solo["weight"] != weights
    ):
        raise ValueError("No such deployed candidate")
    tag = verdict["released"] or "public"
    source = c.pins(
        [
            R / "screen.py",
            R / "serve.py",
            M / "page_path.py",
            "research/public_reader/screen.py",
            *(
                "equisymbol/" + f + ".py"
                for f in ("stream_room", "reading", "reading_room", "page_room")
            ),
            *(
                Path("equisymbol/reading_ui") / f
                for f in ("index.html", "read.js", "read.css", "trail.js", "trail.css")
            ),
            *(
                Path("equisymbol/interleaved_ui") / f
                for f in ("insert.js", "insert.css")
            ),
            *sorted(screen.SAMPLE.glob("train-*.*")),
        ]
    )
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=W) as tmp:
        d = Path(tmp) / "evidence"
        d.mkdir()
        pre = perf_counter()
        with api.open_reader(model="public", device="0") as base:
            post = machine.now()
            reader = serve.upgrade(base, tag, weights)
            hot = machine.now()
            table = exercise(reader, base, d)
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("GPU budget")
            record = dict(
                base_s=post - pre,
                update_s=hot - post,
                peak=peak,
                about=reader.model.about,
            )
        for key, r in table.items():
            for name, value in r["files"].items():
                c.check(d / key / name, value)
        files = {
            str(f.relative_to(d)): c.sha(f) for f in sorted(d.rglob("*")) if f.is_file()
        }
        c.verify(source)
        d.rename(OUT)
    passed = len(table) == 11 and all(all(r["checks"].values()) for r in table.values())
    publish(
        "browser",
        dict(
            bindings=source,
            decision=pin,
            edition=tag,
            files=files,
            hardware=record,
            rows=table,
            passed=passed,
        ),
        tick,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
