"""Replay the public browser, including transfers of its actual file downloads."""

from base64 import b64decode
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import cv2
import torch
from playwright.sync_api import sync_playwright
from equisymbol import reading_room as ui
from equisymbol.visual_dialogue import exchange, surface
from research.stream_runtime import job
from research.train_stream_corpus import energy
from .projection import c, r, ink, device, FILES, INPUTS, E, W, R

MATH = "小梁买了五个苹果，送给朋友两个，还剩几个？请只回答数字。"
UNFAMILIAR = "My colleague wrote ZLVQ in the margin. What does it stand for? There is no other context."
CHAT = "Anna borrowed Kai's green notebook. Noah took the orange one. Who borrowed the green notebook?"
FOLLOW = "Who took the other one?"
TIME = "What time is mentioned on the page? Answer in English."
SAMPLE = Path("equisymbol/sight_ui/examples")
INTERFACE = Path("equisymbol/reading_ui")
CODE = [
    R / "room.py",
    "equisymbol/reading_room.py",
    c.M / "workspace.py",
    c.M / "web.py",
    *[c.M / k for k in FILES],
    *INPUTS,
    *[INTERFACE / name for name in ("index.html", "read.js", "read.css")],
    *[SAMPLE / f"train-page-{i}.png" for i in range(2)],
]


class Browser:
    def __init__(self, tab, server, folder):
        self.tab = tab
        self.server = server
        self.rows = {}
        self.folder = folder
        self.errors = []
        self.events = []
        parent = self

        class Handler(ui.Handler):
            def send(self, data):
                parent.events.append(data)
                return super().send(data)

        server.RequestHandlerClass = Handler
        tab.set_default_timeout(90000)
        tab.on("pageerror", lambda e: self.errors.append(str(e)))
        self.url = f"http://127.0.0.1:{server.server_port}/"
        tab.goto(self.url + "?lang=en")
        self.ready()
        self.screenshot("start")

    def ready(self):
        self.tab.locator("#send:enabled").wait_for()
        assert not self.errors, self.errors

    def screenshot(self, name):
        self.tab.evaluate("document.fonts.ready.then(()=>true)")
        self.tab.screenshot(path=self.folder / (name + ".png"), full_page=True)

    def reset(self):
        self.tab.locator("#reset").click()
        self.tab.locator("#intro").wait_for()
        self.ready()
        self.tab.locator("#sight").uncheck()

    def click(self, name):
        self.tab.get_by_role("button", name=name, exact=True).click()

    def upload(self, where, path):
        with self.tab.expect_file_chooser() as f:
            self.tab.locator("#add" + where.capitalize()).click()
        f.value.set_files(path)
        self.tab.locator("#" + where + "Tag").wait_for()
        self.ready()

    def download(self, button, name):
        with self.tab.expect_download() as chosen:
            self.click(button)
        path = self.folder / name
        chosen.value.save_as(path)
        self.ready()
        return path

    def submit(self, name, text=None, inspect=False):
        assert name not in self.rows
        if text is not None:
            self.tab.locator("#question").fill(text)
        self.ready()
        self.events.clear()
        count = self.tab.locator(".turn").count()
        start = perf_counter()
        self.tab.locator("#send").click()
        card = self.tab.locator(".turn").nth(count)
        card.locator(".response > .actions").or_(
            self.tab.locator("#error:not(:empty)")
        ).first.wait_for()
        assert not self.tab.locator("#error").inner_text(), self.tab.locator(
            "#error"
        ).inner_text()
        self.ready()
        elapsed = perf_counter() - start
        events = self.events.copy()
        assert events[0]["event"] == "reading" and events[-1]["event"] == "done"
        result = events[-1]["answer"]
        assert len(self.server.tabs) == 1
        last = next(iter(self.server.tabs.values()))[1].last
        record, assets = last.export(self.server.model)
        expected = last.result.answer
        exchange.save(self.folder / name, record, assets)
        assert (
            record["stop"] == result["stop"] and result["complete"] == expected.complete
        )
        assert record["text"] == result["text"] and events[0]["path"] == record["path"]
        assert card.locator(".response > .translated").text_content() == (
            record["text"] if record["text"] is not None else "No exact spelling."
        )
        assert (
            b64decode(card.locator(".strip").get_attribute("src").split(",")[-1])
            == assets["answer.png"]
        )
        assert len(events) == len(expected.decisions) + 2
        for i, (step, evt) in enumerate(
            zip(expected.decisions, events[1:-1], strict=True)
        ):
            assert (
                evt["index"] == i
                and evt["event"] == "mark"
                and step.boundary == evt["boundary"]
            )
            assert evt["count"] == len(step.surface)
            if evt["count"]:
                assert b64decode(evt["image"]) == exchange.preview(step.surface)
        if result["cells"]:
            raw = self.download("Save answer · EQG", name + ".eqg")
            assert raw.read_bytes() == assets["answer.eqg"]
            assert r.restore({"glyphs.eqg": raw.read_bytes()}).glyphs == last.glyphs.ink
        if inspect:
            card.locator(".trace summary").first.click()
        self.screenshot(name)
        data = dict(
            name=name,
            path=record["path"],
            images=record["inputs"],
            files=record["files"],
            answer=c.digest(assets["answer.eqg"]),
            output=record["text"],
            stop=record["stop"],
            complete=result["complete"],
            marks=len(expected.decisions),
            cells=result["cells"],
            first_s=result["first_s"],
            seconds=result["seconds"],
            elapsed=elapsed,
            prompt_positions=result["positions"],
            reused=result["reused"],
            follow=last.result.follow,
        )
        self.rows[name] = data
        print(
            name,
            record["path"],
            data["stop"],
            data["marks"],
            round(elapsed, 3),
            flush=True,
        )
        return last

    def run(self):
        tab = self.tab
        tab.locator("#translation").click()
        original = self.submit("typed")
        packet = self.download("Save question", "question.eqg")
        assert packet.read_bytes() == original.question.assets()["glyphs.eqg"]
        if len(original.glyphs.ink):
            self.click("Use as page")
            tab.locator("#pageTag").wait_for()
            again = self.submit("answer-as-source", TIME, True)
            assert again.page.glyphs == original.glyphs.ink
        self.reset()
        self.upload("question", packet)
        glyph = self.submit("stream")
        assert glyph.question.glyphs == original.question.glyphs and glyph.lexical
        self.reset()
        tab.locator("#translation").click()
        tab.locator("#sight").check()
        pic = self.submit("typeset", inspect=True)
        assert pic.question == original.question and not pic.lexical
        self.reset()
        tab.locator("#origin").click()
        self.submit("origin")
        self.reset()
        tab.locator("#compare").click()
        tab.locator("#note").wait_for()
        first = self.submit("travel-a", inspect=True)
        page_file = self.download("Save page", "page.json")
        self.click("Try the other note")
        tab.locator("#note").wait_for()
        second = self.submit("travel-b", inspect=True)
        assert first.question == second.question
        for k, t in enumerate((first, second)):
            assert (
                t.page.picture().tobytes()
                == ink.photo((SAMPLE / f"train-page-{k}.png").read_bytes()).tobytes()
            )
        self.reset()
        self.upload("page", page_file)
        back = self.submit("restored", first.question.spelling())
        assert back.page.glyphs == first.page.glyphs and ink.visual_hash(
            back.page.picture()
        ) == ink.visual_hash(first.page.picture())
        self.reset()
        x = self.folder / "math.png"
        x.write_bytes(r.png(ink.snapshot(MATH, serif=True, damage=11)))
        self.upload("question", x)
        photo = self.submit("camera", inspect=True)
        assert photo.page is None and photo.question.page and not photo.lexical
        self.reset()
        self.submit("initials", UNFAMILIAR)
        self.reset()
        self.submit("conversation", CHAT)
        if tab.locator("#followBox").is_visible():
            assert tab.locator("#follow").is_checked()
            follow = self.submit("follow", FOLLOW)
            assert follow.result.follow and follow.result.reused > 0
        tab.set_viewport_size({"width": 390, "height": 800})
        tab.goto(self.url + "?lang=zh")
        self.ready()
        assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
        self.screenshot("mobile")
        assert not self.errors
        rows = self.rows
        return dict(
            cases=rows,
            stream_equal=rows["typed"]["answer"] == rows["stream"]["answer"],
            page_equal=rows["travel-a"]["answer"] == rows["restored"]["answer"],
            swapped=rows["travel-a"]["answer"] != rows["travel-b"]["answer"],
        )


def visit(model, folder):
    with ui.Room(0, model) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as client:
                browser = client.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = browser.new_page(
                        viewport={"width": 1080, "height": 840}, accept_downloads=True
                    )
                    outcome = Browser(tab, server, folder).run()
                    return outcome
                finally:
                    browser.close()
        finally:
            server.shutdown()
            worker.join()


def run(arm, protocol, freeze):
    clock = c.start()
    if arm not in ("predict", "untouched"):
        raise ValueError(arm)
    cv2.setNumThreads(1)
    root = W / "room"
    dest = root / arm
    result = E / "room" / (arm + ".json")
    if result.exists() or dest.exists():
        raise FileExistsError(dest)
    root.mkdir(parents=True, exist_ok=True)
    original = c.closed("freeze.json", freeze)
    receipt = c.closed("replies/" + arm + ".json", original["arms"][arm])
    bindings = {
        **c.pins(CODE),
        str(E / "room.md"): protocol,
        str(c.E / "freeze.json"): freeze,
    }
    c.verify(bindings)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "browser"
        folder.mkdir()
        with job(0.78) as device_run:
            assert tuple(device_run.gpus) == (0,)
            start = device.tick()
            initial = energy(device_run.gpus)
            model = ui.runtime.load(
                arm, device=device_run.device, expected=receipt["delta"]
            )
            assert model.about["base"] == receipt["gpu"]["base"]["sha256"]
            surface.partner()
            ready = device.tick()
            answer = visit(model, folder)
            done = device.tick()
            final = energy(device_run.gpus)
            gpu = dict(
                device=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated(),
                load_s=ready - start,
                total_s=done - start,
                initial=initial,
                final=final,
                whole_board_j=device.difference(initial, final),
            )
            assert gpu["peak"] <= 19 << 30
        files = {
            str(p.relative_to(folder)): c.sha(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }
        c.verify(bindings)
        folder.rename(dest)
    print(
        "room",
        c.save(
            result,
            dict(
                bindings=bindings,
                model=model.about,
                gpu=gpu,
                files=files,
                cost=c.cost(clock),
                **answer,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
