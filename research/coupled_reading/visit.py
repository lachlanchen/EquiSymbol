"""Exercise the isolated package. Only a fixed photograph or a typed question enters."""

from __future__ import annotations
import json
import sys
import socket
from time import perf_counter
from threading import Thread
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError, sync_playwright
import torch
from equisymbol import reading_lab as ui, coupled
from equisymbol.visual_dialogue import reading, ink
from equisymbol.visual_dialogue.workspace import decoded

if __package__:
    from research.reading_desk import operate as previous
else:
    import previous_desk as previous


class Observed(ui.Room):
    def dispatch(self, key, msg, send):
        response = super().dispatch(key, msg, send)
        op = msg["op"]
        self.called = op
        if op == "ask":
            self.ordinary = response["answer"], self.tabs[key][1].reply.answer
            self.follow = response["follow"]
            self.route = {
                k: msg[k] for k in ("sight", "follow", "view", "document", "limit")
            }
        elif op in ("evidence", "amounts"):
            self.current = response[op]
        elif op == "drawings":
            self.output = response["illustration"]
        return response


class Visit(previous.Session):
    def download(self, control, key, expected):
        # Keep browser download requests from the test below five per second.
        # Inputs, serving path and file contents stay unchanged.
        self.p.wait_for_timeout(220)
        control.scroll_into_view_if_needed()
        super().download(control, key, expected)

    def screen(self, key):
        # The first software frame can still be pending after fonts load.
        # Retry capture only, never the question, inference or click.
        for frame in range(4):
            self.p.evaluate(
                "() => new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))"
            )
            try:
                super().screen(key)
                return
            except PlaywrightError as e:
                if "Unable to capture screenshot" not in str(e) or frame == 3:
                    raise
                size = self.p.evaluate(
                    "[document.documentElement.scrollWidth,document.documentElement.scrollHeight]"
                )
                print("retrying chromium frame", key, frame + 1, size, flush=True)

    def see(self, key):
        self.click("#evidence", "evidence")
        out = self.server.current
        a = out["answer"]
        word = out["word"]
        region = out["region"]
        page = self.source().picture()
        assert out["source"] == ink.visual_hash(page)
        row = self.p.locator(".joint").last
        assert row.locator(".word-preview").get_attribute("src").endswith(word["png"])
        assert row.locator(".answer-preview").get_attribute("src").endswith(a["png"])
        previous.verify_strip(a)
        strip = reading.opaque(decoded(word["stream"]))
        source = page.crop(tuple(word["box"])).convert("RGBA")
        assert (
            len(strip) == 1
            and strip.cells[0].original().size == source.size
            and strip.cells[0].rgba == source.tobytes()
        )
        for which, item in (("answer", a), ("word", word)):
            box = row.locator(".joint-output").nth(int(which == "word"))
            for suffix, property, kind in [
                ("eqg", "stream", "ink"),
                ("png", "png", "png"),
            ]:
                self.download(
                    box.locator(".save-" + kind),
                    key + "-" + which + "." + suffix,
                    decoded(item[property]),
                )
        row.locator("details.photo-details summary").click()
        self.download(
            row.locator(".save-mask"), key + "-mask.png", decoded(region["mask"])
        )
        self.screen(key)
        return dict(
            source=out["source"],
            seconds=out["seconds"],
            answer={k: v for k, v in a.items() if k not in ("png", "stream")},
            word=word["digest"],
            mask=region["digest"],
            area=region["area"],
            box=word["box"],
        )

    def amounts(self, path):
        self.choose(path)
        self.click("#amounts", "amounts")
        out = self.server.current
        photo = self.source().picture()
        assert out["source"] == ink.visual_hash(photo)
        root = self.folder / "private"
        root.mkdir(mode=0o700)
        boxes = {}
        for field in out["fields"]:
            name = field["name"]
            target = self.p.locator('.price-row[data-field="' + name + '"]')
            target.locator("summary").click()
            parts = {}
            for i, key in enumerate(k for k in ("answer", "witness") if field[k]):
                mark = field[key]
                raw = decoded(mark["stream"])
                if key == "witness":
                    crop = photo.crop(tuple(field["box"])).convert("RGBA")
                    assert reading.opaque(raw).cells[0].rgba == crop.tobytes()
                for ext, cls, b in [
                    ("eqg", "ink", raw),
                    ("png", "png", decoded(mark["png"])),
                ]:
                    self.download(
                        target.locator(".save-" + cls).nth(i),
                        "private/" + name + "-" + key + "." + ext,
                        b,
                    )
                parts[key] = previous.digest(raw)
            boxes[name] = dict(
                box=field["box"],
                site=field["site"],
                status=field["status"],
                packets=parts,
            )
            target.locator("summary").click()
        self.screen("private/receipt")
        return dict(checked=boxes, seconds=out["seconds"], source=out["source"])

    def run(self, prompts):
        self.start()
        p = self.p
        self.screen("open")
        general = self.ask("first", "What is the capital of Japan? One word.")
        self.screen("words")
        self.clear()
        self.sample("station", prompts["en-K"])
        station = self.see("station")
        row = p.locator(".joint").last
        row.locator(".joint-output").last.locator(".read-it").click()
        self.ready()
        expected = reading.opaque(
            (self.folder / "station-word.eqg").read_bytes()
        ).cells[0]
        assert self.source().picture().convert("RGBA").tobytes() == expected.rgba
        rebound = self.ask(
            "word-again", "Which letter can you see? Give the letter alone."
        )
        self.screen("word-again")
        self.clear()
        self.sample("station", prompts["en-K"])
        p.locator("#query").fill(prompts["en-C"])
        c = self.see("street")
        self.clear()
        self.sample("station", prompts["en-K"])
        p.locator("#query").fill("")
        item = self.folder / "question.eqg"
        item.write_bytes(reading.take(prompts["en-K"]).assets()["glyphs.eqg"])
        with p.expect_file_chooser() as event:
            p.locator("#upload").click()
        event.value.set_files(item)
        p.locator("#fileBox:not([hidden])").wait_for()
        self.ready()
        assert self.question().glyphs == reading.opaque(item.read_bytes())
        second = self.see("stream")
        assert {k: v for k, v in station.items() if k != "seconds"} == {
            k: v for k, v in second.items() if k != "seconds"
        }
        self.clear()
        illustration = self.drawings(prompts, "water")
        self.clear()
        receipt = self.amounts(
            Path.home() / ".cache/equisymbol/counter-check/lawson.jpg"
        )
        self.clear()
        p.close()
        self.start(True)
        self.sample("station", prompts["zh-K"])
        mobile = self.see("station-zh")
        assert not self.errors
        self.p.close()
        return dict(
            plain=general,
            station=station,
            again=rebound,
            disagreement=c,
            stream=second,
            illustration=illustration,
            receipt=receipt,
            mobile=mobile,
        )


def serve(app, folder, prompts):
    with Observed(app, 0) as server:
        addr = server.server_address
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--run-all-compositor-stages-before-draw"],
                )
                try:
                    results = Visit(server, browser, folder).run(prompts)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            t.join()
    with socket.socket() as probe:
        assert probe.connect_ex(addr) != 0
    assert not any(
        d.in_use for d in app._desk.photo.panel.deltas.values() if d is not None
    )
    return results


def main(root):
    folder = Path(root)
    prompts = json.loads((folder / "prompts.json").read_text())
    t = perf_counter()
    with coupled.opened() as app:
        torch.cuda.synchronize()
        start = perf_counter()
        result = serve(app, folder, prompts)
        torch.cuda.synchronize()
        result.update(
            load_s=start - t,
            wall_s=perf_counter() - t,
            port_closed=True,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            components=app.about["components"],
            parameters=app.about["parameters"],
        )
    (folder / "output.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
