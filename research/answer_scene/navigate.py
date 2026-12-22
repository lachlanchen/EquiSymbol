"""Operate the unmodified browser controls. No target or previous output files."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from threading import Thread
import json
import socket

from playwright.sync_api import sync_playwright
from equisymbol import evidence_room as room
from equisymbol.visual_dialogue import reading, ink
from equisymbol.visual_dialogue.workspace import decoded


def digest(payload):
    return sha256(payload).hexdigest()


class Room(room.Room):
    def dispatch(self, key, msg, send):
        data = super().dispatch(key, msg, send)
        if msg["op"] == "evidence":
            self.observed = data["evidence"]
        if msg["op"] == "ask":
            self.plain = self.tabs[key][1].reply.answer
        return data


class Session:
    def __init__(self, server, browser, root):
        self.server = server
        self.browser = browser
        self.root = root
        self.art = root / "output"
        self.art.mkdir()
        self.screens = {}
        self.errors = []
        self.saved = {}
        self.cases = {}
        self.address = f"http://127.0.0.1:{server.server_port}/"

    def ready(self):
        self.page.wait_for_selector("#clear:enabled")
        alert = self.page.locator("#alert").text_content()
        if alert or self.errors:
            raise RuntimeError((alert, self.errors))

    def start(self, phone):
        w, h = (396, 894) if phone else (1440, 970)
        self.page = self.browser.new_page(
            viewport=dict(width=w, height=h),
            accept_downloads=True,
            device_scale_factor=1,
        )
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.set_default_timeout(120000)
        self.page.goto(self.address + "?lang=" + ("zh" if phone else "en"))
        self.page.wait_for_selector("#status[data-state=on]", state="attached")
        self.ready()
        assert self.page.locator(".diagram-panel").is_hidden()
        assert not self.page.locator('#survey-view option[value="adaptive"]').count()

    def screen(self, key):
        self.ready()
        p = self.page
        p.evaluate("Promise.all(Array.from(document.images,i=>i.src?i.decode():null))")
        p.evaluate("document.activeElement.blur()")
        assert p.evaluate("window.innerWidth === document.documentElement.scrollWidth")
        p.locator("#feed").evaluate("e=>e.scrollTop=e.scrollHeight")
        payload = p.screenshot(
            path=self.art / ("screen-" + key + ".png"),
            full_page=True,
            animations="disabled",
        )
        self.screens[key] = digest(payload)

    def page_file(self, path):
        p = self.page
        with p.expect_file_chooser() as chooser:
            p.locator("#choose").click()
        chooser.value.set_files(path)
        p.wait_for_selector("#seen:not([hidden])")
        self.ready()
        p.wait_for_selector(".diagram-panel:visible")
        actual = next(reversed(self.server.tabs.values()))[1].slot["page"]
        assert ink.visual_hash(actual.picture()) == ink.visual_hash(
            ink.photo(path.read_bytes())
        )

    def save(self, where, identifier, item):
        assert where.get_attribute("data-digest") == item["digest"]
        assert (
            where.locator(".printed-strip").get_attribute("src").endswith(item["png"])
        )
        hashes = {}
        for ext, key in (("eqg", "stream"), ("png", "png")):
            mark = identifier + "." + ext
            with self.page.expect_download() as dl:
                where.locator(".get-" + ext).click()
            self.ready()
            dl.value.save_as(self.art / mark)
            payload = (self.art / mark).read_bytes()
            assert payload == decoded(item[key])
            hashes[ext] = self.saved[mark] = digest(payload)
        assert item["digest"] == hashes["eqg"]
        return hashes

    def ask(self, case):
        k = case["key"]
        self.page_file(self.root / (case["image"] + ".jpg"))
        p = self.page
        p.locator("#query").fill(case["ask"])
        self.server.observed = None
        p.locator("#evidence-now").click()
        self.ready()
        p.wait_for_selector(".evidence-overview")
        data = self.server.observed
        assert data["mode"] == "evidence"
        shown = p.locator("article.evidence-reading").last
        self.screen(k)
        assert (
            shown.locator(".evidence-overview")
            .get_attribute("src")
            .endswith(data["marked"])
        )
        assert shown.locator(".request").get_attribute("src").endswith(data["question"])
        marked = shown.locator(".save-marked")
        shown.locator("summary").click()
        with p.expect_download() as dl:
            marked.click()
        dest = self.art / (k + "-region.png")
        dl.value.save_as(dest)
        assert dest.read_bytes() == decoded(data["marked"])
        self.saved[dest.name] = digest(dest.read_bytes())
        files = {}
        for name in ("writing", "source"):
            item = data[name]
            group = shown.locator("." + name + ".survey-strip")
            files[name] = self.save(group, k + "-" + name, item)
            packet = reading.opaque(decoded(item["stream"]))
            if name == "source":
                assert len(packet) == 1
        self.cases[k] = dict(
            page=data["page"],
            text=data["text"],
            box=data["box"],
            seconds=data["seconds"],
            stop=data["stop"],
            question=digest(decoded(data["question"])),
            marked=digest(decoded(data["marked"])),
            files=files,
        )
        if k == "mercer":
            shown.locator(".source .reuse").click()
            self.ready()
            page = next(reversed(self.server.tabs.values()))[1].slot["page"]
            # A crop reopened as a page preserves the physical source.
            import numpy as np
            from io import BytesIO
            from PIL import Image

            expected = Image.open(BytesIO(decoded(data["source"]["png"]))).convert(
                "RGB"
            )
            assert np.array_equal(
                np.asarray(expected), np.asarray(page.picture().convert("RGB"))
            )

    def run(self):
        tasks = json.loads((self.root / "requests.json").read_bytes())
        self.start(False)
        p = self.page
        p.locator("#query").fill("How many minutes are in two hours?")
        p.locator("#send").click()
        self.ready()
        self.screen("ordinary")
        word = self.server.plain
        plain = dict(
            answer=digest(word.displayed.payload), stop=word.stop, text=word.text
        )
        self.page.close()
        for index, case in enumerate(tasks):
            self.start(index in (1, 3))
            self.ask(case)
            self.page.close()
        return dict(
            screens=self.screens, downloads=self.saved, cases=self.cases, plain=plain
        )


def visit(root: Path, model):
    with Room(model, 0) as server:
        addr = server.server_address
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--run-all-compositor-stages-before-draw"],
                )
                try:
                    r = Session(server, browser, root).run()
                finally:
                    browser.close()
        finally:
            server.shutdown()
            t.join()
    with socket.socket() as sock:
        assert sock.connect_ex(addr) != 0
    r.update(port_closed=True)
    return r
