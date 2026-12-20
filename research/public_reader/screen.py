"""Run in the isolated installation. No gold answers or earlier replies."""

from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
from threading import Thread
from time import perf_counter
import sys
import resource

import cv2
import torch
from playwright.sync_api import sync_playwright

from equisymbol import reading as api, stream_room
from equisymbol.visual_dialogue import ink, reading, exchange
from radial.ilm.tokens import vocabulary

SAMPLE = Path("equisymbol/sight_ui/examples")
LANG = "请译成英文，末班车七点开。"
EN = "Translate into Chinese: The last train leaves at seven."


def digest(raw):
    return sha256(raw).hexdigest()


def sources():
    modules = {}
    for key, m in tuple(sys.modules.items()):
        if key.split(".")[0] in ("equisymbol", "research", "radial") and getattr(
            m, "__file__", None
        ):
            file = Path(m.__file__).resolve().relative_to(Path.cwd())
            modules[str(file)] = digest(file.read_bytes())
    return modules


class Session:
    def __init__(self, tab, server, out):
        self.tab, self.server, self.out = tab, server, out
        self.rows = {}
        self.errors = []
        tab.on("pageerror", lambda err: self.errors.append(str(err)))
        tab.set_default_timeout(120000)
        self.events = []
        log = self.events

        class Handler(stream_room.Handler):
            def send(self, event):
                log.append(event)
                return super().send(event)

        server.RequestHandlerClass = Handler
        tab.goto(f"http://127.0.0.1:{server.server_port}/?lang=en")
        self.ready()

    def ready(self):
        self.tab.locator("#send:enabled").wait_for()
        assert not self.errors, self.errors
        assert not self.tab.locator("#error").inner_text()
        assert self.tab.evaluate("document.documentElement.scrollWidth <= innerWidth")

    def reset(self):
        self.tab.click("#reset")
        self.tab.locator("#intro").wait_for()
        self.ready()

    def upload(self, field, path):
        with self.tab.expect_file_chooser() as action:
            self.tab.locator("#add" + field.capitalize()).click()
        action.value.set_files(path)
        self.tab.locator("#" + field + "Tag").wait_for()
        self.ready()

    def click(self, button):
        self.tab.get_by_role("button", name=button, exact=True).click()

    def download(self, button, key):
        with self.tab.expect_download() as chosen:
            self.click(button)
        path = self.out / key
        chosen.value.save_as(path)
        self.ready()
        return path

    def ask(self, key, text=None):
        tab = self.tab
        if text is not None:
            tab.locator("#question").fill(text)
        n = tab.locator(".turn").count()
        self.events.clear()
        tab.click("#send")
        card = tab.locator(".turn").nth(n)
        card.locator(".response > img.strip").first.or_(
            tab.locator("#error:not(:empty)")
        ).first.wait_for()
        self.ready()
        events = self.events.copy()
        assert events[0]["event"] == "reading" and events[-1]["event"] == "done"
        answer = events[-1]["answer"]
        assert len(self.server.tabs) == 1
        turn = next(iter(self.server.tabs.values()))[1].last
        doc, assets = turn.export(self.server.model)
        exchange.save(self.out / key, doc, assets)
        assert doc["text"] == answer["text"] and doc["stop"] == answer["stop"]
        assert doc["path"] == events[0]["path"]
        preview = card.locator("img.strip").first.get_attribute("src").split(",")[-1]
        assert b64decode(preview) == assets["answer.png"]
        assert card.locator(".response > .translated").first.text_content() == (
            "No exact spelling." if doc["text"] is None else doc["text"]
        )
        assert len(events) == len(turn.result.answer.decisions) + 2
        for i, (mark, step) in enumerate(
            zip(events[1:-1], turn.result.answer.decisions, strict=True)
        ):
            assert mark["event"] == "mark" and mark["index"] == i
            assert mark["boundary"] == step.boundary and mark["count"] == len(
                step.surface
            )
            if mark["count"]:
                assert b64decode(mark["image"]) == exchange.preview(step.surface)
        assert answer["cells"] > 0
        actual = self.download("Save answer · EQG", key + ".eqg").read_bytes()
        assert (
            assets["answer.eqg"] == actual and reading.opaque(actual) == turn.glyphs.ink
        )
        assert turn.result.answer.complete == answer["complete"]
        tab.evaluate("document.fonts.ready.then(()=>true)")
        tab.screenshot(path=self.out / (key + ".png"), full_page=True)
        self.rows[key] = dict(
            text=answer["text"],
            stop=answer["stop"],
            cells=answer["cells"],
            steps=len(events) - 2,
            complete=answer["complete"],
            route=answer["view"]["route"],
            prompt=answer["positions"],
            seconds=answer["seconds"],
            first_s=answer["first_s"],
            files=doc["files"],
        )
        print(key, answer["stop"], len(events) - 2, flush=True)
        return turn

    def run(self):
        tab = self.tab
        en = self.ask("typed", EN)
        req = self.download("Save question", "typed.eqg.input.eqg")
        assert req.read_bytes() == en.question.assets()["glyphs.eqg"]
        self.click("Use as page")
        tab.locator("#pageTag").wait_for()
        check = self.ask(
            "again", "What time is mentioned on the page? Answer in English."
        )
        assert check.page.glyphs == en.glyphs.ink
        self.reset()
        self.upload("question", req)
        glyph = self.ask("glyph")
        self.reset()
        token = self.out / "tokens.json"
        token.write_text(
            json.dumps(dict(vocabulary="native", ids=vocabulary().encode(EN)))
        )
        self.upload("question", token)
        token_turn = self.ask("tokens")
        assert en.question == glyph.question == token_turn.question
        assert en.glyphs.payload == glyph.glyphs.payload == token_turn.glyphs.payload
        assert (
            en.result.answer.record()
            == glyph.result.answer.record()
            == token_turn.result.answer.record()
        )
        self.reset()
        self.ask("chinese", LANG)
        self.reset()
        tab.click("#compare")
        tab.locator("#note").wait_for()
        first = self.ask("travel-a")
        saved = self.download("Save page", "page.json")
        self.click("Try the other note")
        tab.locator("#note").wait_for()
        second = self.ask("travel-b")
        for i, turn in enumerate((first, second)):
            assert (
                turn.page.picture().tobytes()
                == ink.photo((SAMPLE / f"train-page-{i}.png").read_bytes()).tobytes()
            )
        self.reset()
        self.upload("page", saved)
        back = self.ask("restored", first.question.spelling())
        assert back.page.assets() == first.page.assets()
        assert first.glyphs.payload == back.glyphs.payload
        for i in range(2):
            for j in range(2):
                self.reset()
                p, q = (
                    SAMPLE / f"train-page-{i}.png",
                    SAMPLE / f"train-question-{j}.jpg",
                )
                self.upload("page", p)
                self.upload("question", q)
                record = self.ask(f"photo-{i}-{j}")
                for field, item, path in (
                    ("page", record.page, p),
                    ("question", record.question, q),
                ):
                    assert (
                        item.picture().tobytes()
                        == ink.photo(path.read_bytes()).tobytes()
                    )
                    assert record.optics[field].cuts and len(item.positions) > 1
        self.reset()
        tab.click("#twoNotes")
        tab.locator("#reversePictures:enabled").wait_for()
        mixed = self.ask("inline")
        assert self.rows["inline"]["route"] == "inline"
        assert (
            self.download("Save question", "mixed.eqg").read_bytes()
            == mixed.question.assets()["glyphs.eqg"]
        )
        return self.rows


def main(out):
    out.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    cv2.setNumThreads(1)
    with api.open_reader(model="public", device="0", replay=True) as reader:
        ready = perf_counter()
        with stream_room.Room(0, reader) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                with sync_playwright() as engine:
                    browser = engine.chromium.launch(
                        headless=True,
                        args=["--disable-gpu", "--disable-background-networking"],
                    )
                    try:
                        tab = browser.new_page(
                            viewport=dict(width=1120, height=860), accept_downloads=True
                        )
                        cases = Session(tab, server, out).run()
                    finally:
                        browser.close()
            finally:
                server.shutdown()
                thread.join()
        memory = torch.cuda.max_memory_allocated()
        assert memory <= 19 << 30
        report = dict(
            cases=cases,
            about=reader.model.about,
            sources=sources(),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu_peak=memory,
            reserved=torch.cuda.max_memory_reserved(),
            model_load=ready - start,
            seconds=perf_counter() - start,
        )
        (out / "browser.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False)
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
