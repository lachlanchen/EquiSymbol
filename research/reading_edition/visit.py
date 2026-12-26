"""Exercise the actual web application in an isolated install with public inputs.

The visitor receives no predictions. Its observers are restricted to saving
the server's own replies and matching them to what the browser downloads.
"""

from __future__ import annotations
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Thread
from time import perf_counter
import json
import sys
import socket

from PIL import Image
import cv2
import torch
from playwright.sync_api import sync_playwright

from equisymbol import ilm_room, ilm_reader
from equisymbol.visual_dialogue import reading, print_run


ASK = "How much is 17 plus 28? Reply with the number only."
DIRECTORY = Path("evidence/stream-v1/reading-desk")


class Watch(ilm_room.Room):
    def dispatch(self, key, msg, send):
        record = super().dispatch(key, msg, send)
        if msg["op"] == "write":
            self.answer = record["answer"]
            self.used = self.tabs[key][1].slot["question"]
            self.last_page = self.tabs[key][1].slot["page"]
            self.follow = record["follow"]
        return record


class Test:
    def __init__(self, host, window, folder):
        self.host = host
        self.p = window
        self.folder = folder
        self.cases = {}
        self.errors = []
        window.on("pageerror", lambda e: self.errors.append(str(e)))
        window.set_default_timeout(90000)
        window.goto(f"http://127.0.0.1:{host.server_port}/")
        window.locator("#device.ready").wait_for()

    def wait(self):
        self.p.locator("#reset:enabled").wait_for()
        assert not self.errors
        note = self.p.locator("#notice").inner_text()
        if note:
            raise ValueError(note)

    def snap(self, name):
        assert self.p.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        self.p.screenshot(path=str(self.folder / (name + ".png")), full_page=True)

    def download(self, which, file):
        with self.p.expect_download() as event:
            self.p.locator(which).last.click()
        event.value.save_as(str(self.folder / file))
        return (self.folder / file).read_bytes()

    def write(self, tag, prompt=None):
        self.wait()
        if prompt:
            self.p.locator("#query").fill(prompt)
        self.host.answer = None
        self.p.locator("#send").click()
        self.wait()
        result = self.host.answer
        assert result is not None and self.p.locator(".output .line").last.is_visible()
        q = self.host.used
        d = dict(
            question=q.spelling(),
            image=q.glyphs.fingerprint,
            source=self.host.last_page.glyphs.fingerprint
            if self.host.last_page is not None
            else None,
            follow=self.host.follow,
            reused=result["trace"].get("reused", 0),
        )
        for k in (
            "arm",
            "mode",
            "seconds",
            "first",
            "status",
            "count",
            "stop",
            "route",
            "complete",
            "text",
            "aligned",
            "numbered",
            "size",
            "hash",
        ):
            if k in result:
                d[k] = result[k]
        if "stream" in result:
            packet = self.download('.output a[download="answer.eqg"]', tag + ".eqg")
            proof = self.download(
                '.output a[download="answer.png"]', tag + "-proof.png"
            )
            assert packet == b64decode(result["stream"]) and proof == b64decode(
                result["png"]
            )
            visible = reading.opaque(packet)
            assert visible.fingerprint == result["hash"]
            trace = result["trace"]
            data = trace["answer"] if d["mode"] == "illustrate" else trace
            with Image.open(BytesIO(proof)) as page:
                assert print_run.recover(page, data["boxes"]) == visible
            d["packet_sha256"] = sha256(packet).hexdigest()
            d["proof_sha256"] = sha256(proof).hexdigest()
            element = self.p.locator(".output details").last
            element.locator("summary").click()
            saved = self.download('.output a[download="trace.json"]', tag + ".json")
            assert json.loads(saved)["trace"] == json.loads(json.dumps(trace))
            element.locator("summary").click()
            if d["mode"] == "evidence":
                self.p.locator(".output").last.locator("details summary").first.click()
                raw = self.download('a[download="selection.eqg"]', tag + "-source.eqg")
                assert raw == b64decode(result["selection"])
                chosen = reading.opaque(raw)
                assert len(chosen) == 1
                assert (
                    chosen.cells[0].original().convert("RGB").tobytes()
                    == self.host.last_page.picture()
                    .crop(tuple(trace["original"]["box"]))
                    .convert("RGB")
                    .tobytes()
                )
        self.cases[tag] = d
        print("delivered", tag, d.get("count"), round(d["seconds"], 3), flush=True)
        self.snap(tag)
        return d

    def clear(self):
        self.p.locator("#reset").click()
        self.wait()

    def option(self):
        if not self.p.locator("#settings").is_visible():
            self.p.locator("#options").click()

    def visit(self):
        self.snap("initial")
        p = self.p
        # Invalid files are handled as files, never as an implicit prompt.
        p.locator("#qfile").set_input_files(
            dict(
                name="invalid.eqg",
                mimeType="application/octet-stream",
                buffer=b"invalid",
            )
        )
        p.locator("#notice:not(:empty)").wait_for()
        assert self.host.tabs and p.locator(".output").count() == 0
        self.clear()
        base = self.write("typed", ASK)
        if self.host.follow:
            self.write(
                "follow", "Now subtract three from the result. Give only the number."
            )
        self.clear()
        original = self.host.app._desk.reader
        ids = original.proc.tokenizer.encode(ASK, add_special_tokens=False)
        content = json.dumps(dict(vocabulary="qwen", ids=ids)).encode()
        p.locator("#qfile").set_input_files(
            dict(name="question.json", mimeType="application/json", buffer=content)
        )
        p.locator("#qattachment").wait_for()
        tokens = self.write("tokens")
        assert tokens["image"] == base["image"]
        self.clear()
        glyphs = reading.take(ASK).assets()["glyphs.eqg"]
        p.locator("#qfile").set_input_files(
            dict(
                name="question.eqg", mimeType="application/octet-stream", buffer=glyphs
            )
        )
        p.locator("#qattachment").wait_for()
        strip = self.write("glyphs")
        assert strip["image"] == base["image"]
        self.clear()
        # Each fitted writer gets two fresh, public questions with a real continuation.
        # Changes to an ineligible arm must hide its follow-up control.
        for variant in ("gain", "ink", "plane", "tile"):
            self.option()
            p.locator("#arm").select_option(variant)
            start = self.write(variant, ASK)
            assert start["arm"] == variant and not start["reused"]
            if start["follow"]:
                p.locator("#arm").select_option("original")
                assert not p.locator("#followbox").is_visible()
                p.locator("#arm").select_option(variant)
                assert p.locator("#follow").is_checked()
                then = self.write(
                    variant + "-follow",
                    "Now subtract three from the result. Give only the number.",
                )
                assert then["arm"] == variant and then["reused"] > 0
            self.clear()
        final = self.write("restored", ASK)
        assert final["arm"] == "original"
        self.clear()
        p.locator("#water").click()
        self.wait()
        assert p.locator(".output").count() == 0
        atlas = self.write("water")
        if atlas.get("size"):
            p.locator(".output .tools button").first.click()
            self.wait()
            p.locator("#paper").wait_for()
            asked = self.write("reentered", "Briefly describe the page in English.")
            assert asked["source"] == atlas["hash"]
        self.clear()
        p.locator("#parcel").click()
        p.locator("#paper").wait_for()
        self.wait()
        self.write("parcel")
        p.locator("#language").click()
        self.snap("chinese")
        p.locator('[data-mode="evidence"]').click()
        self.write("location", "Which place received the parcel?")
        self.clear()
        p.locator("#language").click()
        p.locator("#qfile").set_input_files(str(DIRECTORY / "parcel-zh-0.png"))
        p.locator("#qattachment").wait_for()
        self.write("image", "请简要说明这段文字的大意。")
        self.clear()
        p.locator("#origin").click()
        self.wait()
        self.write("origin")
        self.clear()
        p.locator("#language").click()
        p.set_viewport_size(dict(width=390, height=844))
        self.snap("phone")
        assert not self.errors
        return dict(
            identical_questions=len(
                {case["image"] for case in (base, tokens, strip, final)}
            )
            == 1,
            identical_packets=len(
                {case["packet_sha256"] for case in (base, tokens, strip, final)}
            )
            == 1,
            malformed_rejected=True,
            history="follow" in self.cases,
            reentered="reentered" in self.cases,
        )


def main(name):
    directory = Path(name)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = perf_counter()
    with ilm_reader.opened("0", columns="off") as model:
        torch.cuda.synchronize()
        loaded = perf_counter()
        with Watch(model, 0) as server:
            port = server.server_port
            t = Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with sync_playwright() as web:
                    browser = web.chromium.launch(headless=True, args=["--disable-gpu"])
                    try:
                        page = browser.new_page(
                            viewport=dict(width=1392, height=974),
                            locale="en-US",
                            accept_downloads=True,
                        )
                        visit = Test(server, page, directory)
                        checks = visit.visit()
                        page.close()
                    finally:
                        browser.close()
            finally:
                server.shutdown()
                t.join(timeout=30)
                assert not t.is_alive()
        with socket.socket() as sock:
            sock.settimeout(2)
            assert sock.connect_ex(("127.0.0.1", port)) != 0
        assert not model._gate.active and not model._gate.delta.in_use
        data = dict(
            cases=visit.cases,
            checks=checks,
            about=model.about,
            load_s=loaded - start,
            run_s=perf_counter() - loaded,
            port_closed=True,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    (directory / "browser.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
