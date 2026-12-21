"""Exercise a stock installation in Chromium, keeping the replies and both transfers."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
from threading import Thread
from time import perf_counter
from tempfile import TemporaryDirectory
from importlib.metadata import version

import torch
from playwright.sync_api import sync_playwright

from equisymbol import sightline, sightline_room as room
from equisymbol.visual_dialogue import (
    exchange,
    reading,
    sightline as s,
    sightline_session as live,
    prompt,
    session,
)
from research.reading_field.emit import checksum
from research.follow_ink import machine
from research.visual_dialogue import common as c

OUT = Path("evidence/stream-v1/sightline")
EXAMPLE = Path("equisymbol/sight_ui/examples")
ARTICLE = "406bacb14d965eaee2258a1466c5bc2cb05c51ebbf35016682e75d8b9a6a30be"
RESISTORS = "Resistor A: 8 ohms\nResistor B: 5 ohms"
WHICH = "Which resistor has the smaller resistance? Give just its letter."
ZH = "请用一句话解释林和木的字形关系。"
TABLE = "How many more Chinese drawing requests did Action get right than Convolution? Show the subtraction."
FOLLOW = "How many signs did Action wrongly divert? Give only the number."


def dependencies():
    m = Path("equisymbol/visual_dialogue")
    return c.pins(
        [
            OUT / "plan.md",
            OUT / "article.png",
            "equisymbol/sightline.py",
            "equisymbol/sightline_room.py",
            "equisymbol/reading_room.py",
            "research/sightline/desk.py",
            "research/reading_field/emit.py",
            "research/reading_field/fetch.py",
            "evidence/stream-v1/reading-field/source.json",
            EXAMPLE / "calendar-page-0.png",
            EXAMPLE / "calendar-question-0.jpg",
            *(
                m / (name + ".py")
                for name in "sightline sightline_session reading session web workspace exchange ink printed_question reading_field foveal mixed layout intake print_page".split()
            ),
            *(room.UI.relative_to(Path.cwd()) / f[0] for f in room.FILES.values()),
            *machine.FILES,
        ]
    )


def fingerprint(b):
    return sha256(b).hexdigest()


def clean(page):
    page.wait_for_selector("#clear:enabled")
    error = page.locator("#alert").text_content()
    if error:
        raise RuntimeError(error)


def getfile(page, control, path):
    with page.expect_download() as take:
        control.click()
    take.value.save_as(path)
    return path.read_bytes()


def compare_strokes(marks, answer):
    assert len(marks) == len(answer.feedback) == len(answer.decisions)
    for i, (event, d) in enumerate(zip(marks, answer.decisions, strict=True)):
        assert (
            event["index"] == i
            and event["count"] == len(d.surface)
            and event["boundary"] == d.boundary
        )
        if event["count"]:
            assert room.decoded(event["png"]) == exchange.preview(d.surface)
        else:
            assert event["png"] is None


class Record(room.Room):
    """Observe the real HTTP boundary. Keep neither cookies nor session handles."""

    last = None

    def dispatch(self, key, msg, send):
        if msg["op"] != "ask":
            return super().dispatch(key, msg, send)
        observed = []

        def relay(v):
            if v["event"] == "mark":
                observed.append(v.copy())
            return send(v)

        result = super().dispatch(key, msg, relay)
        tab = self.tabs[key][1]
        self.last = observed, result["answer"], tab.reply
        return result


class Visit:
    def __init__(self, web, p, folder):
        self.reader = web.reader
        self.web, self.p, self.folder = web, p, folder
        self.followed = None
        self.rows = {}
        self.errors = []
        self.page = None
        p.set_default_timeout(120000)
        p.on("pageerror", lambda x: self.errors.append(str(x)))
        p.goto(f"http://127.0.0.1:{web.server_port}/")
        p.wait_for_selector("#status[data-state=on]")
        clean(p)

    def new(self):
        self.p.locator("#clear").click()
        clean(self.p)
        self.p.wait_for_selector("#empty:not([hidden])")
        self.page = None
        self.followed = None
        assert self.p.locator(".turn").count() == 0

    def take(self, source, *, question=False):
        p = self.p
        with p.expect_file_chooser() as item:
            p.locator("#upload" if question else "#choose").click()
        item.value.set_files(source)
        clean(p)
        p.wait_for_selector("#askPic[src]" if question else "#seen:not([hidden])")
        if not question:
            self.page = self.tab().slot["page"]
            assert self.page is not None

    def tab(self):
        assert len(self.web.tabs) == 1
        return next(iter(self.web.tabs.values()))[1]

    def image(self, name):
        p = self.p
        p.evaluate("Promise.all(Array.from(document.images,x=>x.src?x.decode():null))")
        assert not self.errors and p.evaluate(
            "window.innerWidth===document.documentElement.scrollWidth"
        )
        p.screenshot(path=self.folder / (name + ".png"), full_page=True)

    def budget(self, view="whole", doc=False):
        p = self.p
        p.locator(".settings summary").click()
        if doc:
            p.locator("#document").check()
        p.select_option("#view", view)
        p.locator(".settings summary").click()

    def repeat(self, reply, sight, follow, document, view):
        query = reply.turn.question
        source = None if follow else self.page
        req, alphabet = s.native(self.reader.proc, query, source, document, view, sight)
        assert reply.turn.lexical == alphabet
        if follow:
            assert self.followed is not None
            prev = session.Past(self.followed, None)
            boundary = (prompt.END,) + tuple(
                self.reader.proc.tokenizer.encode("\n", add_special_tokens=False)
            )
            req = live.Transcript(
                prev.content.ids + boundary + req.ids, prev.content.planes + req.planes
            )
            assert reply.turn.result.reused == prev.n > 0
        else:
            assert reply.turn.result.reused == 0
        assert len(req.ids) == reply.turn.result.prompt_positions
        a = reply.answer
        self.followed = (
            live.Transcript(req.ids + a.feedback[:-1], req.planes)
            if a.complete
            else None
        )
        started = perf_counter()
        replay = s.write(self.reader.net, req, reply.limit, None)
        return dict(
            request=checksum(req),
            replay=replay.record(),
            exact=a.record() == replay.record()
            and replay.displayed.payload == a.displayed.payload,
            seconds=perf_counter() - started,
        )

    def ask(
        self, name, words="", *, sight=True, view="whole", follow=False, document=False
    ):
        p = self.p
        p.locator("#query").fill(words)
        if not document:
            p.locator("#visual").set_checked(sight)
        if p.locator("#follow").is_visible():
            p.locator("#follow").set_checked(follow)
        elif follow:
            raise RuntimeError("No follow-up available")
        if view != "whole" or document or p.locator("#view").input_value() != view:
            self.budget(view, document)
        prior = p.locator(".answer").count()
        self.web.last = None
        p.locator("#send").click()
        clean(p)
        assert self.web.last is not None and p.locator(".answer").count() == prior + 1
        events, note, reply = self.web.last
        answer = reply.answer
        if words:
            assert reply.turn.question.spelling() == words
        compare_strokes(events, answer)
        feed = p.locator(".turn").last
        if answer.text:
            assert feed.locator(".plain").text_content() == answer.text
        folder = self.folder / name
        folder.mkdir()
        body = feed.locator(":scope > .actions button")
        stream = getfile(p, body.nth(0), folder / "answer.eqg")
        preview = getfile(p, body.nth(1), folder / "answer.png")
        assert stream == room.decoded(note["stream"]) == answer.displayed.payload
        assert (
            preview
            == room.decoded(note["png"])
            == exchange.preview(answer.displayed.ink)
        )
        if len(answer.displayed.ink):
            assert (
                reading.restore({"glyphs.eqg": stream}).glyphs == answer.displayed.ink
            )
        question = reply.turn.question
        # Include only the deliberate examples, never browser state.
        (folder / "question.png").write_bytes(reading.png(question.picture()))
        for fname, part in question.assets().items():
            (folder / ("input-" + fname)).write_bytes(part)
        if self.page is not None:
            (folder / "page.png").write_bytes(reading.png(self.page.picture()))
        self.image(name)
        new = self.repeat(reply, sight and not document, follow, document, view)
        self.rows[name] = dict(
            query=words or "calendar-question-0.jpg",
            question=question.glyphs.fingerprint,
            source=self.page.glyphs.fingerprint if self.page is not None else None,
            marks=len(events),
            answer=answer.record(),
            timing={
                k: v
                for k, v in note.items()
                if k
                in ("seconds", "first", "positions", "reused", "path", "view", "grids")
            },
            fresh=new,
            follow=follow,
            sight=sight and not document,
            document=document,
            source_size=len(self.page.glyphs) if self.page is not None else None,
            downloaded=dict(stream=fingerprint(stream), png=fingerprint(preview)),
        )
        print(
            name,
            len(events),
            note["path"],
            note["seconds"],
            answer.complete,
            "fresh",
            new["exact"],
            flush=True,
        )
        return self.tab().chat.history is not None

    def visits(self):
        p = self.p
        if self.ask("ice", "Why does ice float on water? Give one sentence."):
            self.ask(
                "translate",
                "Translate your explanation into Chinese in one sentence.",
                follow=True,
            )
        self.new()
        if self.rows["ice"]["answer"]["size"]:
            self.take(self.folder / "ice" / "answer.eqg")
            assert self.page.glyphs.fingerprint == self.rows["ice"]["answer"]["visible"]
            self.ask("reuse", "Which substance is mentioned here? Use one word.")
        self.new()
        p.locator("#language").click()
        self.ask("wood", ZH)
        p.set_viewport_size(dict(width=390, height=844))
        self.image("wood-mobile")
        p.set_viewport_size(dict(width=1320, height=862))
        self.new()
        self.ask("alphabet", ZH, sight=False)
        self.new()
        p.locator("#language").click()
        p.locator("#typePage").click()
        p.fill("#passage", RESISTORS)
        p.locator("#paste").click()
        clean(p)
        self.page = self.tab().slot["page"]
        assert self.page.spelling() == RESISTORS
        self.ask("eight", WHICH)
        p.locator("#pos").fill(str(RESISTORS.index("8") + 1))
        p.locator("#pos").press("Tab")
        clean(p)
        p.fill("#edit", "3")
        p.locator("#place").click()
        clean(p)
        assert self.tab().chat.history is None
        changed = self.tab().slot["page"]
        assert changed.spelling() == RESISTORS.replace("8", "3")
        assert (
            sum(
                g != h
                for g, h in zip(
                    self.page.glyphs.cells, changed.glyphs.cells, strict=True
                )
            )
            == 1
        )
        self.page = changed
        self.ask("three", WHICH)
        self.new()
        self.take(OUT / "article.png")
        original = self.page
        assert (
            original.picture().tobytes()
            == s.ink.photo((OUT / "article.png").read_bytes()).tobytes()
        )
        with TemporaryDirectory() as tmp:
            saved = Path(tmp) / "folio.json"
            packet = getfile(p, p.locator("#getPage"), saved)
            manual = room.material(self.reader, json.loads(packet))
            assert manual.assets() == original.assets()
            if self.ask("table", TABLE, view="full2560"):
                self.ask("signs", FOLLOW, view="full2560", follow=True)
            self.new()
            self.take(saved)
            assert self.page.assets() == original.assets()
            self.ask("restored", FOLLOW, view="full2560", document=True)
        self.new()
        photo = EXAMPLE / "calendar-page-0.png"
        query = EXAMPLE / "calendar-question-0.jpg"
        self.take(photo)
        self.take(query, question=True)
        self.ask("calendar")
        extra = self.reader.read(
            query.read_bytes(), page=photo.read_bytes(), sight=True
        )
        actual = self.rows["calendar"]
        return dict(
            rows=self.rows,
            errors=self.errors,
            uploads_roundtrip=True,
            calendar_api=extra.answer.record(),
            calendar_matches=actual["answer"] == extra.answer.record(),
        )


def show(reader, folder):
    folder.mkdir(parents=True, exist_ok=False)
    with Record(reader, 0) as server:
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    p = browser.new_page(
                        viewport={"width": 1320, "height": 862}, accept_downloads=True
                    )
                    data = Visit(server, p, folder).visits()
                    data["chromium"] = browser.version
                    return data
                finally:
                    browser.close()
        finally:
            server.shutdown()
            t.join()


def main():
    import sys

    (expected,) = sys.argv[1:]
    c.check(OUT / "plan.md", expected)
    c.check(OUT / "article.png", ARTICLE)
    bound = dependencies()
    target = OUT / "desk.json"
    if target.exists():
        raise FileExistsError(target)
    first = machine.sample(0)
    start = perf_counter()
    with sightline.opened("0") as reader:
        ready = machine.now()
        with TemporaryDirectory(dir=OUT) as tmp:
            folder = Path(tmp) / "examples"
            result = show(reader, folder)
            end = machine.now()
            last = machine.sample(0)
            c.verify(bound)
            qual = [x["fresh"]["exact"] for x in result["rows"].values()]
            item = dict(
                model=reader.about,
                bindings=bound,
                prepare_s=ready - start,
                desk_s=end - ready,
                fresh_equal=sum(qual),
                calls=len(qual),
                joules=machine.consumed(first, last),
                samples=[first, last],
                gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated(),
                versions={
                    name: version(name)
                    for name in ("torch", "transformers", "Pillow", "playwright")
                },
                files={
                    str(f.relative_to(folder)): c.sha(f)
                    for f in sorted(folder.rglob("*"))
                    if f.is_file()
                },
                **result,
            )
            if (OUT / "examples").exists():
                raise FileExistsError(OUT / "examples")
            folder.rename(OUT / "examples")
            print(c.save(target, item), flush=True)


if __name__ == "__main__":
    main()
