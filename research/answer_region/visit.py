"""Exercise the public UI from a directory containing the small checkout only.

The driver has the example prompts, never the saved masks, replies or expected
answers. Public pages only. No cookies or session handles enter its results.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import socket
import sys
from threading import Thread
from time import perf_counter

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from equisymbol import inspect_answer as desk
from equisymbol.visual_dialogue import exchange, reading
from equisymbol.visual_dialogue.workspace import decoded

PHOTOS = (
    Path("evidence/stream-v1/answer-region/coffee.png"),
    Path("evidence/stream-v1/sightline/article.png"),
)


def digest(data):
    return sha256(data).hexdigest()


class Observed(desk.Room):
    def dispatch(self, key, msg, send):
        result = super().dispatch(key, msg, send)
        if msg["op"] == "ask":
            self.ordinary = result["answer"], self.tabs[key][1].reply.answer
        if msg["op"] in ("locate", "compare"):
            self.last = msg["op"], result["record"], result["seconds"]
        return result


def image(data):
    with Image.open(BytesIO(data)) as im:
        return np.asarray(im).copy()


def verify_cut(region, source):
    mask_raw = decoded(region["mask"])
    assert digest(mask_raw) == region["digest"]
    mask = image(mask_raw)
    assert source.size == tuple(region["size"]) and mask.shape == source.size[::-1]
    assert np.isin(mask, [0, 255]).all() and int((mask > 0).sum()) == region["area"]
    original = np.array(source.convert("RGBA"))
    original[mask == 0] = 0
    taken = np.zeros_like(original)
    for tile in region["tiles"]:
        cell = reading.opaque(decoded(tile["packet"]))
        assert len(cell.cells) == 1 and cell.fingerprint == tile["id"]
        x, y, u, v = tile["bounds"]
        taken[y:v, x:u] = cell.cells[0].pixels()
    assert bool(region["tiles"]) == bool(region["area"]) and np.array_equal(
        taken, original
    )


def verify_strip(a):
    folio = reading.opaque(decoded(a["stream"]))
    assert folio.fingerprint == a["hash"]
    assert exchange.preview(folio) == decoded(a["png"])
    return {k: a[k] for k in ("hash", "raw", "text", "stop", "complete")} | {
        "packet": digest(decoded(a["stream"])),
        "png": digest(decoded(a["png"])),
    }


class Browser:
    def __init__(self, server, browser, folder):
        self.server = server
        self.browser = browser
        self.folder = folder
        self.errors = []
        self.zoom = False

    def start(self, zh=False):
        self.zoom = zh
        w, h = (392, 861) if zh else (1420, 970)
        p = self.p = self.browser.new_page(
            viewport=dict(width=w, height=h), accept_downloads=True
        )
        p.set_default_timeout(100000)
        p.on("pageerror", lambda e: self.errors.append(str(e)))
        p.goto(
            "http://127.0.0.1:"
            + str(self.server.server_port)
            + "/?lang="
            + ("zh" if zh else "en")
        )
        p.wait_for_selector("#status[data-state=on]", state="attached")
        self.ready()
        assert p.locator(".inspections").is_hidden()

    def ready(self):
        p = self.p
        p.wait_for_selector("#clear:enabled")
        status = p.locator("#alert").text_content()
        if status or self.errors:
            raise RuntimeError(status or self.errors[-1])

    def screen(self, key):
        self.ready()
        p = self.p
        p.evaluate("Promise.all(Array.from(document.images,x=>x.src?x.decode():null))")
        assert p.evaluate("window.innerWidth===document.documentElement.scrollWidth")
        p.screenshot(path=self.folder / (key + ".png"), full_page=True)

    def download(self, control, key, expected):
        path = self.folder / key
        with self.p.expect_download() as event:
            control.click()
        event.value.save_as(path)
        self.ready()
        if path.read_bytes() != expected:
            raise ValueError("Browser download differs from the produced glyphs")

    def source(self):
        return next(reversed(self.server.tabs.values()))[1].slot["page"]

    def ordinary(self, q, key):
        self.start()
        p = self.p
        p.locator("#query").fill(q)
        p.locator("#send").click()
        self.ready()
        v, answer = self.server.ordinary
        assert (
            v["path"] == "vision" and v["text"] == answer.text and self.source() is None
        )
        assert p.locator(".answer > img").get_attribute("src").endswith(v["png"])
        self.download(
            p.locator(".turn").last.get_by_role(
                "button", name="Save glyphs", exact=True
            ),
            key + ".eqg",
            decoded(v["stream"]),
        )
        self.screen(key)
        p.close()
        return dict(
            answer=verify_strip(v), feedback=answer.feedback, positions=v["positions"]
        )

    def area(self, key):
        p = self.p
        source = self.source()
        p.locator("#locate:enabled").click()
        self.ready()
        op, v, elapsed = self.server.last
        assert op == "locate" and self.source() is source
        card = p.locator(".inquiry[data-operation=locate]").last
        assert (
            card.locator(".evidence-preview").get_attribute("data-mask") == v["digest"]
        )
        a = v["answer"]
        assert card.locator(".paper-answer img").get_attribute("data-hash") == a["hash"]
        verify_cut(v, source.picture())
        actions = card.locator(".actions button")
        # With no selected pixels there are no region-specific actions.
        assert card.locator(".area-as-source").count() == len(v["tiles"])
        if v["tiles"]:
            assert len(v["tiles"]) == 1
            self.download(
                actions.nth(1), key + "-cut.eqg", decoded(v["tiles"][0]["packet"])
            )
        n = 2 if v["tiles"] else 0
        self.download(actions.nth(n), key + "-mask.png", decoded(v["mask"]))
        self.download(actions.nth(n + 1), key + ".eqg", decoded(a["stream"]))
        self.screen(key)
        return dict(
            answer=verify_strip(a),
            elapsed=elapsed,
            mask=v["digest"],
            area=v["area"],
            box=v["box"],
            tiles=[tile["id"] for tile in v["tiles"]],
        )

    def comparison(self, key):
        p = self.p
        source = self.source()
        p.locator("#compare:enabled").click()
        self.ready()
        op, v, elapsed = self.server.last
        assert op == "compare" and self.source() is source
        card = p.locator(".inquiry[data-operation=compare]").last
        assert card.locator(".comparison").get_attribute("data-status") == v["status"]
        records = []
        assert len(v["rows"]) in (3, 6)
        for r in v["rows"]:
            cell = card.locator('button[data-id="' + r["id"] + '"]')
            a = r["answer"]
            assert cell.locator("img").get_attribute("data-hash") == a["hash"]
            self.download(cell, key + "-" + r["id"] + ".eqg", decoded(a["stream"]))
            records.append(
                dict(id=r["id"], witness=r["witness"], answer=verify_strip(a))
            )
        self.screen(key)
        return dict(
            elapsed=elapsed, status=v["status"], selected=v["selected"], calls=records
        )

    def run(self, questions, plain, again):
        a = self.ordinary(plain, "before")
        rows = []
        reused = readback = None
        for n, q in enumerate(questions, 1):
            self.start(zh=n == 3)
            p = self.p
            key = str(n)
            with p.expect_file_chooser() as item:
                p.locator("#choose").click()
            item.value.set_files(PHOTOS[0 if n <= 3 else 1])
            self.ready()
            p.wait_for_selector("#seen:not([hidden])")
            p.locator("#query").fill(q)
            region = self.area(key + "-region")
            assert p.locator("#query").input_value() == q
            verdict = self.comparison(key + "-agreement")
            assert p.locator("#query").input_value() == q
            rows.append(dict(question=q, region=region, verdict=verdict))
            if reused is None and region["tiles"]:
                p.locator(".area-as-source").first.click()
                self.ready()
                assert p.locator("#query").input_value() == ""
                orig = (self.folder / (key + "-region-cut.eqg")).read_bytes()
                glyph = reading.opaque(orig).cells[0].original()
                expected = desk.area.ink.photo(desk.png(glyph)).convert("RGB")
                got = self.source().picture().convert("RGB")
                np.testing.assert_array_equal(got, expected)
                p.locator("#query").fill(again)
                reused = dict(row=n, question=again, area=self.area("next"))
            if readback is None and region["answer"]["text"]:
                btn = (
                    p.locator(".inquiry[data-operation=locate]")
                    .first.locator(".actions button")
                    .last
                )
                btn.click()
                self.ready()
                readback = dict(row=n, visible=self.source().glyphs.fingerprint)
                assert readback["visible"] == region["answer"]["hash"]
            p.close()
        b = self.ordinary(plain, "after")
        assert not self.errors
        return dict(
            before=a,
            after=b,
            isolated=a == b,
            rows=rows,
            selected=reused,
            answer_as_source=readback,
            browser=self.browser.version,
        )


def serve(reader, folder, args):
    tools = desk.Inspection(reader)
    with Observed(tools, 0) as server:
        addr = server.server_address
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    records = Browser(server, browser, folder).run(**args)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            t.join()
    with socket.socket() as probe:
        assert probe.connect_ex(addr) != 0
    assert not any(d.in_use for d in tools.panel.deltas.values() if d is not None)
    return records | dict(
        port_closed=True, parameters=tools.parameters, model=tools.panel.model
    )


def main(root):
    folder = Path(root)
    args = json.loads((folder / "prompts.json").read_text())
    tick = perf_counter()
    with desk.app.opened("0") as reader:
        torch.cuda.synchronize()
        start = perf_counter()
        outcome = serve(reader, folder, args)
        torch.cuda.synchronize()
        outcome.update(
            load_s=start - tick,
            wall_s=perf_counter() - tick,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    (folder / "output.json").write_text(
        json.dumps(outcome, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
