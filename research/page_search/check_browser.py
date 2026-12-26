"""Use the shipped source files and ordinary UI with no research imports."""

from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from threading import Thread
from time import perf_counter

import cv2
from playwright.sync_api import sync_playwright
import torch

from equisymbol import open_volume as api, volume_room as ui
from equisymbol.visual_dialogue import ink, reading
from radial.stream_folio import png


class Capture(ui.Room):
    def dispatch(self, key, msg, send):
        out = super().dispatch(key, msg, send)
        if msg["op"] == "write":
            self.output = out["answer"]
            self.printed = self.tabs[key][1].slot["page"].picture()
        if msg["op"] == "find":
            self.found = out["search"]
        return out


def check(room, out, text):
    warnings = []
    with sync_playwright() as w:
        browser = w.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            p = browser.new_page(
                viewport=dict(width=1440, height=992),
                locale="en-US",
                accept_downloads=True,
            )
            p.on("pageerror", lambda e: warnings.append(str(e)))
            p.set_default_timeout(95000)
            p.goto(f"http://127.0.0.1:{room.server_port}/")
            q = p.locator
            q("#device.ready").wait_for()
            q("#options").click()
            q("#arm").select_option("ink")
            assert q("#limit").input_value() == "192"
            q("#options").click()
            q("#query").fill(text)
            q("#lookup:enabled").click()
            q("#lookup:enabled").wait_for()
            if err := q("#notice").inner_text():
                raise ValueError(err)
            assert not warnings and q(".matches").count() == 1
            assert q("body").evaluate("x=>x.scrollWidth<=x.clientWidth")
            p.screenshot(path=str(out / "reply.png"), full_page=True)
            with p.expect_download() as capture:
                q('.output a[download="answer.eqg"]').last.click()
            dst = out / "browser.eqg"
            capture.value.save_as(str(dst))
            original = dst.read_bytes()
            assert original == b64decode(room.output["stream"])
            assert reading.opaque(original).fingerprint == room.output["hash"]
            q(".matches").click()
            q(".registration[open]").wait_for()
            q(".matchControls input").press("End")
            assert (
                q(".matchControls output")
                .inner_text()
                .startswith(str(len(room.found["matches"])) + " /")
            )
            assert q(".registration").evaluate("x=>x.scrollWidth<=x.clientWidth")
            p.screenshot(path=str(out / "search.png"))
            p.keyboard.press("Escape")
            q(".registration").wait_for(state="detached")
            assert not warnings
            return dict(
                captured=room.found,
                page=ink.visual_hash(room.printed),
                reply=sha256(original).hexdigest(),
                stop=room.output["stop"],
                text=room.output["text"],
            )
        finally:
            browser.close()


def main(book, folder):
    out = Path(folder)
    window = json.loads((out / "requests.json").read_text())
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    start = perf_counter()
    with api.volume(book) as doc, api.ilm_reader.opened("0", columns="off") as app:
        search = api.VolumeReader(app, doc, index=out / "index")
        assert search.reused
        torch.cuda.synchronize()
        load = perf_counter() - start
        with Capture(ui.desk.Writers(app), search, port=0) as room:
            port = room.server_port
            t = Thread(target=room.serve_forever, daemon=True)
            t.start()
            try:
                browser = check(room, out, window[0]["q"])
                assert browser["captured"]["entry"]["rgb"] == browser["page"]
            finally:
                room.shutdown()
                t.join(timeout=30)
                assert not t.is_alive()
        with socket.socket() as sock:
            sock.settimeout(2)
            assert sock.connect_ex(("127.0.0.1", port)) != 0
        # Only now open each designated source, in independent clean turns.
        for r in window:
            im = doc.read(r["page"] - 1)
            raw = png(im)
            info, files = api.ilm_reader.issue(
                app, r["q"], page=raw, mode="ask", arm="ink", limit=192, sight=True
            )
            assert (
                info["path"] == "vision"
                and api.ink.visual_hash(im) == search.pages[r["page"] - 1].rgb
            )
            info["given"] = r["page"]
            info["rgb"] = api.ink.visual_hash(im)
            api.exchange.save(out / "given" / r["label"], info, files)
        assert not app._gate.active and not app._gate.delta.in_use
        browser.update(
            port_closed=True,
            load_s=load,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    (out / "browser.json").write_text(
        json.dumps(browser, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
