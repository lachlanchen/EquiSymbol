"""Visit the clean install. Only test fixtures know about browser instrumentation."""

from __future__ import annotations

from pathlib import Path
from threading import Thread
from time import perf_counter
import json
import socket
import sys

import cv2
import torch
from playwright.sync_api import sync_playwright

from equisymbol import ilm_memory as memory, space_glyphs
from equisymbol.visual_dialogue import reading

if __package__:
    from research.reading_edition.visit import Test
else:
    from baseline import Test

ASK = (
    "Two trains leave at 09:15 and 09:43. How many minutes apart? Give only the number."
)
LONG = "Explain the difference between a library and a bookstore to a child in two short sentences."
SOURCE = Path("evidence/stream-v1/reading-desk/parcel-zh-1.png")
PAGE = "上文中包裹一共盖了几枚印章？请只写一个数字。"


class Watch(memory.Room):
    def dispatch(self, key, msg, send):
        record = super().dispatch(key, msg, send)
        if msg["op"] == "write":
            self.answer = record["answer"]
            self.used = self.tabs[key][1].slot["question"]
            self.last_page = self.tabs[key][1].slot["page"]
            self.follow = record["follow"]
        return record


class Desk(Test):
    def write(self, tag, prompt=None):
        data = super().write(tag, prompt)
        if data.get("size"):
            folder = self.folder / (tag + "-paragraph")
            folder.mkdir()
            for name in ("sheet.png", "cuts.json"):
                self.download(f'.output a[download="{name}"]', f"{folder.name}/{name}")
            before = (self.folder / (tag + ".eqg")).read_bytes()
            assert space_glyphs.unpack(folder) == before
            cuts = json.loads((folder / "cuts.json").read_text())
            assert cuts["paragraph"] and cuts["source"] == data["hash"]
            data["display"] = dict(
                size=cuts["shape"], cells=len(cuts["cells"]), rgba_sha256=cuts["pixels"]
            )
        return data

    def turn(self, tag, arm, prompt=None):
        out = self.write(tag, prompt)
        assert out["arm"] == arm
        trace = self.host.answer["trace"]
        if arm == "line":
            item = trace["method"]["selection"]
            assert item["plane"] == (item["estimate"] > item["threshold"])
            assert item["threshold"] == 0.5
            assert item["retained"] == bool(out["reused"])
            out.update(selection=item)
        return out

    def choose(self, name):
        self.clear()
        self.option()
        self.p.locator("#arm").select_option(name)

    def visit(self):
        p = self.p
        original = self.turn("first", "original", ASK)
        tokens = self.host.app._desk.reader.proc.tokenizer.encode(
            ASK, add_special_tokens=False
        )
        for name in memory.EXTRA:
            self.choose(name)
            start = self.turn(name, name, ASK)
            assert not start["reused"]
            if start["follow"]:
                p.locator("#arm").select_option("original")
                assert not p.locator("#followbox").is_visible()
                p.locator("#arm").select_option(name)
                assert p.locator("#follow").is_checked()
                child = self.turn(
                    name + "-next",
                    name,
                    "If the later train is delayed by ten minutes, how many minutes apart now? Give just the number.",
                )
                assert child["reused"] > 0
                if name == "line":
                    assert child["selection"] == dict(start["selection"], retained=True)
            self.choose(name)
            p.locator("#file").set_input_files(str(SOURCE))
            p.locator("#paper").wait_for()
            self.wait()
            second = self.turn(name + "-photo", name, PAGE)
            assert second["source"] and not second["reused"]
            self.choose(name)
            self.turn(name + "-open", name, LONG)
        # Identical surface. The forecast must see the visible prompt on all routes.
        for tag, suffix, content in (
            (
                "pieces",
                "json",
                json.dumps(dict(vocabulary="qwen", ids=tokens)).encode(),
            ),
            ("cells", "eqg", reading.take(ASK).assets()["glyphs.eqg"]),
        ):
            self.choose("line")
            p.locator("#qfile").set_input_files(
                dict(
                    name="input." + suffix,
                    mimeType="application/octet-stream",
                    buffer=content,
                )
            )
            p.locator("#qattachment").wait_for()
            self.wait()
            r = self.turn(tag, "line")
            for field in (
                "image",
                "packet_sha256",
                "selection",
                "proof_sha256",
                "stop",
            ):
                assert r[field] == self.cases["line"][field]
        self.choose("line")
        p.locator("#qfile").set_input_files(str(SOURCE))
        p.locator("#qattachment").wait_for()
        self.wait()
        self.turn(
            "question-picture", "line", "Translate the first line only into English."
        )
        self.choose("line")
        p.locator("#sight").uncheck()
        self.turn("spelling", "line", LONG)
        self.clear()
        p.locator("#language").click()
        self.snap("chinese")
        p.locator("#water").click()
        self.wait()
        self.write("chinese-water")
        self.snap("original-chinese")
        self.clear()
        if p.locator("html").get_attribute("lang") != "en":
            p.locator("#language").click()
        p.locator("#water").click()
        self.wait()
        water = self.write("water")
        self.snap("english-water")
        page_action = p.locator(".read-picture").count() - 1
        marks = self.host.answer.get("drawings")
        if marks:
            from base64 import b64decode

            earlier = reading.opaque((self.folder / "water.eqg").read_bytes())
            selected = reading.opaque(b64decode(marks))
            assert selected.cells == tuple(
                earlier.cells[a["cell"]] for a in water["aligned"]
            )
            p.locator(".inspect-marks").last.click()
            self.wait()
            p.locator("#paper").wait_for()
            assert p.locator("#arm").input_value() == "observe"
            if len(selected) >= 2:
                p.locator("#open-tray").click()
                p.locator("#tray[open]").wait_for()
                for ix in (1, 0, 1):
                    p.locator("#tray-cells button").nth(ix).click()
                self.snap("drawing-order")
                p.set_viewport_size(dict(width=390, height=934))
                self.snap("drawing-phone")
                p.set_viewport_size(dict(width=1392, height=974))
                p.locator("#tray-done").click()
            explain = self.turn("explain", "observe", "简短地描述你看到的笔画。")
            assert explain["source"] == selected.fingerprint
            assert (
                reading.opaque((self.folder / "explain.eqg").read_bytes()).cells[
                    : len(selected)
                ]
                == selected.cells
            )
        assert page_action >= 0 and water["display"]["cells"] == water["size"]
        p.locator(".read-picture").nth(page_action).click()
        self.wait()
        p.locator("#paper").wait_for()
        assert p.locator("#arm").input_value() == "original"
        read = self.turn(
            "from-print",
            "original",
            "图中的说明提到了哪两种书体？请按出现的顺序用中文只写名称。",
        )
        im = self.host.last_page.picture()
        from equisymbol.visual_dialogue import ink

        src = ink.photo((self.folder / "water-paragraph" / "sheet.png").read_bytes())
        assert (
            read["source"]
            and im.size == src.size
            and im.convert("RGB").tobytes() == src.tobytes()
        )
        assert self.host.last_page.page is not None
        self.snap("reader-view")
        self.choose("observe")
        stack = (self.folder / "mixed" / "prefix.eqg").read_bytes()
        p.locator("#file").set_input_files(
            dict(name="input.eqg", mimeType="application/octet-stream", buffer=stack)
        )
        p.locator("#paper").wait_for()
        self.wait()
        p.locator("#limit").fill("128")
        marks = self.turn(
            "drawings", "observe", "Which marks repeat? Describe only what you see."
        )
        assert marks["source"] == reading.opaque(stack).fingerprint
        assert (self.folder / "drawings.eqg").read_bytes() == (
            self.folder / "mixed" / "answer.eqg"
        ).read_bytes()
        self.clear()
        p.locator("#limit").fill("192")
        again = self.turn("last", "original", ASK)
        assert all(
            original[k] == again[k]
            for k in ("text", "complete", "stop", "packet_sha256", "proof_sha256")
        )
        # Re-enter only the detected originals, never their numbered previews.
        self.choose("original")
        p.locator("#file").set_input_files(str(SOURCE))
        p.locator("#paper").wait_for()
        self.wait()
        captured = next(iter(self.host.tabs.values()))[1].slot["page"]
        assert captured.positions is not None and len(captured.glyphs) >= 2
        p.locator("#open-tray").click()
        p.locator("#tray[open]").wait_for()
        for ix in (0, 1, 0):
            p.locator("#tray-cells button").nth(ix).click()
        self.snap("regions")
        selected = self.download("#tray-eqg", "selection.eqg")
        cells = captured.glyphs.cells
        received = reading.opaque(selected)
        assert received.cells == (cells[0], cells[1], cells[0])
        p.locator("#tray-replace:enabled").click()
        p.locator("#tray").wait_for(state="hidden")
        self.wait()
        self.option()
        p.locator("#arm").select_option("observe")
        current = self.turn(
            "selected",
            "observe",
            "Describe the visible marks from left to right. Which positions repeat?",
        )
        assert current["source"] == received.fingerprint
        assert (
            reading.opaque((self.folder / "selected.eqg").read_bytes()).cells[:3]
            == received.cells
        )
        assert self.host.last_page.page is None
        assert not self.errors
        return dict(
            original_crops=dict(
                available=len(captured.glyphs),
                indices=[0, 1, 0],
                received=received.fingerprint,
                boxes=[q.box for q in captured.positions[:2]],
            ),
            entries=len(self.cases),
            restored=True,
            same_glyphs=True,
            followups=sum(bool(o["reused"]) for o in self.cases.values()),
        )


def main(name):
    directory = Path(name)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    start = perf_counter()
    with memory.base.opened("0", columns="off") as runner:
        model = memory.Writers(runner)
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
                        visit = Desk(server, page, directory)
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
        assert not runner._gate.active and not runner._gate.delta.in_use
        assert set(model.about["memories_loaded"]) == set(memory.EXTRA)
        assert not any(model.get(k).busy for k in memory.EXTRA)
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
