"""Check live interactions against downloaded bytes. This file stays outside the app."""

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
from equisymbol import visual_desk as ui
from equisymbol.visual_dialogue import ink, reading
from equisymbol.visual_dialogue.workspace import decoded

if __package__:
    from research.coupled_reading import visit as base
else:
    import earlier as base


class Observed(ui.Room):
    def dispatch(self, key, msg, send):
        data = super().dispatch(key, msg, send)
        op = msg["op"]
        self.called = op
        if op == "ask":
            self.ordinary = data["answer"], self.tabs[key][1].reply.answer
            self.route = {
                k: msg[k] for k in ("sight", "follow", "view", "document", "limit")
            }
            self.follow = data["follow"]
        if op in ("evidence", "find"):
            self.current = data[op]
        return data


class Desk(base.Visit):
    def download_mark(self, row, name, value, label):
        box = row.locator(".joint-output." + label)
        assert (
            box.locator(".joint-mark img").get_attribute("src").endswith(value["png"])
        )
        for suffix, prop, kind in [("eqg", "stream", "ink"), ("png", "png", "png")]:
            self.download(
                box.locator(".save-" + kind),
                name + "-" + label + "." + suffix,
                decoded(value[prop]),
            )

    def read(self, name, find=False):
        self.click(
            "#find-word" if find else "#evidence", "find" if find else "evidence"
        )
        row = self.p.locator(".joint").last
        out = self.server.current
        page = self.source().picture()
        assert out["source"] == ink.visual_hash(page)
        result = {
            "source": out["source"],
            "seconds": out["seconds"],
            "optics": out["optics"],
        }
        coord = dict(source=out["source"], size=list(page.size))
        if not find:
            reply = out["answer"]
            result["answer"] = base.previous.verify_strip(reply)
            self.download_mark(row, name, reply, "answer")
        for k in ("returned",) if find else ("word", "returned"):
            choice = out[k]
            coord[k] = list(choice["box"])
            expected = page.crop(tuple(choice["box"])).convert("RGBA")
            payload = decoded(choice["stream"])
            strip = reading.opaque(payload)
            assert (
                len(strip) == 1
                and strip.cells[0].original().size == expected.size
                and strip.cells[0].rgba == expected.tobytes()
            )
            assert choice["digest"] == base.previous.digest(payload)
            result[k] = dict(
                box=choice["box"], mark=strip.cells[0].digest, digest=choice["digest"]
            )
            self.download_mark(row, name, choice, k)
        self.screen(name + "-cards")
        row.locator(".photo-details summary").click()
        if not find:
            region = out["region"]
            result["area"] = region["area"]
            result["mask"] = region["digest"]
            coord["region"] = region["box"]
            self.download(
                row.locator(".save-mask"), name + "-mask.png", decoded(region["mask"])
            )
        assert row.locator(".word-bounds").count() == (1 if find else 2)
        coord.update(
            search=out["optics"]["search"], used_query=out["optics"]["used_query"]
        )
        self.download(
            row.locator(".save-location"),
            name + ".json",
            json.dumps(coord, separators=(",", ":")).encode(),
        )
        self.screen(name)
        print("inspected", name, coord, flush=True)
        return result

    def run(self, prompts):
        self.start()
        self.screen("open")
        plain = self.ask("plain", "What is the capital of Japan? One word.")
        self.screen("words")
        self.clear()
        results = {}
        for key in ("en-K", "en-C", "en-D"):
            self.sample("station", prompts["en-K"])
            self.p.locator("#query").fill(prompts[key])
            results[key] = self.read(key)
            self.clear()
        # An issued stream enters again as the next question without retyping.
        self.sample("station", prompts["en-K"])
        self.p.locator("#query").fill("")
        item = self.folder / "question.eqg"
        item.write_bytes(reading.take(prompts["en-K"]).assets()["glyphs.eqg"])
        with self.p.expect_file_chooser() as event:
            self.p.locator("#upload").click()
        event.value.set_files(item)
        self.p.locator("#fileBox:not([hidden])").wait_for()
        self.ready()
        assert self.question().glyphs == reading.opaque(item.read_bytes())
        stream = self.read("stream")
        assert {k: v for k, v in stream.items() if k != "seconds"} == {
            k: v for k, v in results["en-K"].items() if k != "seconds"
        }
        self.clear()
        self.choose(
            Path("evidence/stream-v1/printed-address/sources/mercer.jpg").resolve()
        )
        self.p.locator("#query").fill(prompts["mercer"])
        results["mercer"] = self.read("mercer")
        self.p.locator("#query").fill("MERCER")
        search = self.read("search", True)
        self.p.locator(".joint").first.locator(".returned .read-it").click()
        self.ready()
        cell = reading.opaque((self.folder / "mercer-returned.eqg").read_bytes()).cells[
            0
        ]
        assert self.source().picture().convert("RGBA").tobytes() == cell.rgba
        again = self.ask("again", "What word do you see?")
        self.screen("again")
        self.clear()
        self.p.close()
        self.start(True)
        for key in ("zh-C", "zh-E"):
            self.sample("station", prompts["zh-K"])
            self.p.locator("#query").fill(prompts[key])
            results[key] = self.read(key)
            self.clear()
        self.p.close()
        assert not self.errors
        return dict(
            plain=plain, items=results, stream=stream, search=search, again=again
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
                    results = Desk(server, browser, folder).run(prompts)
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
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with ui.opened() as app:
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
