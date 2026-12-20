"""Exercise the user-facing stream editor on the measured, unmodified reader."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import cv2
import torch
from playwright.sync_api import sync_playwright

from equisymbol import reading as api, stream_room as room
from equisymbol.visual_dialogue import flow, runtime, consult, mixed, surface
from research.visual_dialogue import device
from research.visual_input import room as plain
from research.consultation import visit as book
from research.visual_replay import browser as previous
from . import sources as s
from .sources import E, W, R, c

LAST = c.BASE / "visual-replay" / "browser.json"
PRIOR = c.HOME / "visual-replay" / "browser"
OUT = W / "interface"
FINAL = E / "browser.json"


class Screen(book.Browser):
    """Capture the same event stream as the application. The writer is unaltered."""

    def __init__(self, tab, server, folder):
        self.tab, self.server, self.folder = tab, server, folder
        self.events = []
        self.rows = {}
        self.errors = []
        self.language = "en"
        history = self.events

        class Handler(room.Handler):
            def send(self, data):
                history.append(data)
                return super().send(data)

        server.RequestHandlerClass = Handler
        tab.set_default_timeout(90000)
        tab.on("pageerror", lambda e: self.errors.append(str(e)))
        self.url = f"http://127.0.0.1:{server.server_port}/"
        tab.goto(self.url + "?lang=en")
        self.ready()
        self.screenshot("start")

    def click(self, name):
        if self.language == "zh":
            name = {
                "Save answer · EQG": "保存回答 · EQG",
                "Save question": "保存问题",
            }.get(name, name)
        return super().click(name)

    def view(self):
        return next(
            x["answer"]["view"]
            for x in self.events
            if x.get("event") == "done" and "answer" in x
        )

    def bench(self, src, release):
        prev = c.consume(
            W / "replies/predict-inline/answers.jsonl.gz",
            release["files"]["answers.jsonl.gz"],
        )
        count = 0
        subjects = set()
        exact = 0
        # Fix the response size to the 48 decisions used in collection.
        self.tab.locator("#limit").evaluate("s=>s.add(new Option('48','48',true,true))")
        for (q, packet), written in zip(s.inputs(src), prev, strict=True):
            assert written["id"] == q["id"]
            if q["subject"] in subjects:
                continue
            subjects.add(q["subject"])
            self.reset()
            name = "item-" + str(count)
            path = self.folder / (name + "-input.eqg")
            path.write_bytes(packet)
            self.upload("question", path)
            turn = self.submit(name)
            view = self.view()
            out = turn.result.answer
            count += 1
            right = (
                turn.question.assets()["glyphs.eqg"] == packet
                and c.digest(turn.glyphs.payload) == written["packet"]
                and c.orjson.loads(c.orjson.dumps(out.record())) == written["record"]
                and c.orjson.loads(c.orjson.dumps(view)) == written["view"]
            )
            exact += int(right)
        assert count == 17 and not self.errors
        return dict(queries=count, match=exact)

    def notes(self, reader):
        answers = {}
        photos = [(plain.SAMPLE / f"train-page-{i}.png").read_bytes() for i in range(2)]
        for lang in ("en", "zh"):
            self.tab.goto(self.url + "?lang=" + lang)
            self.language = lang
            self.ready()
            assert self.tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
            for swap in (0, 1):
                self.reset()
                self.tab.click("#twoNotes")
                self.tab.locator("#reversePictures:enabled").wait_for()
                if swap:
                    self.tab.click("#reversePictures")
                name = lang + ("-reversed" if swap else "-notes")
                self.screenshot(name + "-request")
                text = self.tab.input_value("#question")
                a, b = ("〔2〕", "〔1〕") if swap else ("〔1〕", "〔2〕")
                before, after = text.split(a)
                mid, end = after.split(b)
                parts = (before, photos[swap], mid, photos[1 - swap], end)
                expected = mixed.splice(*parts)
                current = self.submit(name)
                view = self.view()
                assert current.question == expected
                assert view["route"] == "inline" and len(view["pictures"]) == 2
                raw = self.download("Save question", name + "-input.eqg")
                assert raw.read_bytes() == expected.assets()["glyphs.eqg"]
                direct, trace = reader.read_stream(*parts, limit=192)
                assert direct.question == current.question
                same = (
                    direct.result.answer.record() == current.result.answer.record()
                    and direct.glyphs.payload == current.glyphs.payload
                    and trace == view
                )
                row = self.rows[name]
                item = dict(
                    text=row["output"],
                    stop=row["stop"],
                    answer=row["answer"],
                    screen=c.sha(self.folder / (name + ".png")),
                    view=view,
                    same_api=same,
                    request=c.sha(raw),
                    steps=row["marks"],
                    seconds=row["seconds"],
                )
                answers[name] = item
                if not swap:
                    self.reset()
                    self.upload("question", raw)
                    follow = self.submit(lang + "-reopened")
                    item["same_packet"] = bool(
                        follow.question == current.question
                        and follow.glyphs.payload == current.glyphs.payload
                        and follow.result.answer.record()
                        == current.result.answer.record()
                        and self.view() == view
                    )
        self.reset()
        self.tab.set_viewport_size(dict(width=390, height=844))
        self.tab.click("#twoNotes")
        self.tab.locator("#reversePictures:enabled").wait_for()
        assert self.tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
        self.screenshot("mobile")
        assert not self.errors
        return answers


def exercise(reader, folder, mode, *args):
    folder.mkdir()
    with room.Room(0, reader) as server:
        work = Thread(target=server.serve_forever)
        work.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = browser.new_page(
                        viewport={"width": 1176, "height": 864}, accept_downloads=True
                    )
                    check = Screen(tab, server, folder)
                    return getattr(check, mode)(*args)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            work.join()


def run(rules, last, result, recount):
    start = c.start()
    cv2.setNumThreads(1)
    if OUT.exists() or FINAL.exists():
        raise FileExistsError(OUT)
    old = c.read(LAST, last)
    review = s.verified("recount", recount)
    report = s.verified("result", result)
    c.verify(old["bindings"])
    assert (
        old["eligible"]
        and report["candidate"]
        and review["bindings"][str(E / "result.json")] == result
    )
    seal = s.verified("freeze", report["freeze"])
    emit = s.verified("replies/predict-inline", seal["manifest"]["predict/inline"])
    c.verify({str(PRIOR / name): value for name, value in old["files"].items()})
    files = {
        **old["bindings"],
        **report["bindings"],
        str(LAST): last,
        str(E / "result.json"): result,
        str(E / "recount.json"): recount,
        str(E / "interface.md"): rules,
        **c.pins(
            [
                R / "interface.py",
                "equisymbol/stream_room.py",
                room.ASSETS / "insert.js",
                room.ASSETS / "insert.css",
                *plain.CODE,
            ]
        ),
    }
    c.verify(files)
    with TemporaryDirectory(dir=W) as tmp:
        tmp = Path(tmp)
        root = tmp / "screen"
        root.mkdir()
        with device.job(0.78) as job:
            assert tuple(job.gpus) == (0,)
            initial = device.energy(job.gpus)
            launch = device.tick()
            model = runtime.load(
                "predict", device=job.device, expected=old["model"]["writer"]["adapter"]
            )
            surface.partner()
            model = flow.Reader(model)
            with consult.Books(model, expanded=True) as books:
                reader = api.Reader(model, books)
                assert books.about == old["model"]
                ready = device.tick()
                exercise(reader, root / "regular", "run")
                runs = exercise(reader, root / "books", "study")
                checked = device.tick()
                citations = exercise(
                    reader, root / "benchmark", "bench", seal["src"], emit
                )
                measured = device.tick()
                examples = exercise(reader, root / "public", "notes", reader)
                end = device.tick()
            final = device.energy(job.gpus)
            gpu = dict(
                peak=torch.cuda.max_memory_allocated(),
                device=torch.cuda.get_device_name(),
                initial=initial,
                final=final,
                joules=device.difference(initial, final),
                load_s=ready - launch,
                previous_s=checked - ready,
                benchmark_s=measured - checked,
                examples_s=end - measured,
            )
            assert gpu["peak"] <= 19 << 30
        compare = {
            k: previous.compare(PRIOR / k, root / k) for k in ("regular", "books")
        }
        before = c.read(PRIOR / "books/records.json")
        after = c.read(root / "books/records.json")
        fields = ("state", "complete", "proposed", "entry", "drawings")
        statuses = before.keys() == after.keys() == runs["cases"].keys() and all(
            before[k][f] == after[k][f] for k in before for f in fields
        )
        decision = bool(
            statuses
            and all(v["match"] for v in compare.values())
            and citations["queries"] == citations["match"]
            and all(
                x["same_api"] and x.get("same_packet", True) for x in examples.values()
            )
        )
        c.verify(files)
        hashes = previous.all_files(root)
        root.rename(OUT)
    answer = dict(
        bindings=files,
        archive=hashes,
        client_at_review=c.sha("equisymbol/reading.py"),
        comparison=compare,
        prior_statuses=statuses,
        benchmark=citations,
        examples=examples,
        eligible=decision,
        gpu=gpu,
        cost=c.cost(start),
    )
    print("checked", c.save(FINAL, answer), decision, citations, compare, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
