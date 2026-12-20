"""Fixed public questions against the private interactive edition in Chromium."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
import sys

from PIL import Image
from playwright.sync_api import sync_playwright
import torch
import cv2

from equisymbol import book_chat as app
from equisymbol.visual_dialogue import (
    consult,
    reference_book,
    surface,
    runtime,
    exchange,
    ink,
)
from research.visual_dialogue import common as c, device
from research.visual_input import room as standard
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import choose as s

r = consult.reading
TRIAL = [
    [
        "water",
        "水",
        "How did the Chinese character 水 change over time? Explain briefly in English.",
        "typed",
    ],
    ["river", "水", "请参考书页解释“水”的早期字形。看不清的地方请说明。", "picture"],
    [
        "fire",
        "火",
        "For 火, which historical forms does this entry actually show?",
        "glyphs",
    ],
    [
        "wood",
        "木",
        "How does the oldest picture of 木 compare with the seal form?",
        "picture",
    ],
    [
        "study",
        "學",
        "What's the English definition of 學 in this entry? Give only the printed definition.",
        "typed",
    ],
    [
        "root",
        "origin",
        "What language did the word origin come from? Answer using only this entry.",
        "typed",
    ],
    [
        "suffix",
        "-less",
        "What does the English ending -less mean? Use the dictionary if possible.",
        "picture",
    ],
    ["english", "origin", "请把 origin 这个词的词源资料翻译成中文。", "glyphs"],
    [
        "word",
        "biology",
        "Explain the parts of the word biology, using the evidence on this page.",
        "typed",
    ],
    [
        "source",
        "女",
        "Tell me about the shapes for 女 using only the pictures in this entry.",
        "typed",
    ],
    [
        "absent",
        "zlmqxnv",
        "What is the meaning of zlmqxnv according to the dictionary?",
        "typed",
    ],
]
SPEC = "a45eeb472cef82a3a1002c28730ec91bf47c917f5c19f6c80b33c54c01c6044e"
RESULT = s.E / "browser.json"
DEST = s.W / "browser"
FOLLOW = "Give just its Mandarin pronunciation from the page."
TRAIN = "Translate into Chinese: The last train leaves at seven."


def evidence(card, tab, data):
    page = b64decode(
        card.locator(".citation .entry").get_attribute("src").split(",")[1]
    )
    assert page == b64decode(data["image"])
    sheet = Image.open(BytesIO(page)).convert("RGB")
    assert data["pixels"] == ink.visual_hash(sheet)
    captions = card.locator(".citation figcaption").all_inner_texts()
    slots = [
        j for j, refs in enumerate(data["credits"]) if any(x.get("stage") for x in refs)
    ]
    assert captions == [data["labels"][j] for j in slots]
    with tab.expect_download() as d:
        card.locator(".citation .outline").click()
    raw = d.value.path().read_bytes()
    assert raw == b64decode(data["rows"]["value"])
    marks = r.opaque(raw)
    assert len(marks) == len(data["boxes"])
    for mark, box in zip(marks.cells, data["boxes"], strict=True):
        assert mark == r.Glyph.from_image(sheet.crop(tuple(box)))
    for k, j in enumerate(slots):
        canvas = card.locator(".citation canvas").nth(k)
        src = canvas.evaluate("(c)=>c.toDataURL('image/png')")
        part = Image.open(BytesIO(b64decode(src.split(",")[1])))
        assert part.size == marks.cells[j].original().size
        assert (
            part.convert("RGB").tobytes()
            == marks.cells[j].original().convert("RGB").tobytes()
        )
    return page, raw, len(slots)


class Browser(standard.Browser):
    def __init__(self, tab, server, folder):
        self.tab, self.server, self.folder = tab, server, folder
        self.rows = {}
        self.errors = []
        self.events = []
        parent = self

        class Handler(app.Handler):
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

    def consult(self, name, q, view):
        self.reset()
        if view == "typed":
            self.tab.locator("#question").fill(q)
        else:
            if view == "picture":
                raw = r.png(ink.snapshot(q, serif=True, damage=11))
                file = self.folder / (name + "-question.png")
            else:
                raw = r.take(q).assets()["glyphs.eqg"]
                file = self.folder / (name + "-question.eqg")
            file.write_bytes(raw)
            self.upload("question", file)
        self.events.clear()
        start = perf_counter()
        self.tab.locator("#books").click()
        self.tab.locator(
            ".response > .actions,.citation + .no-response,#error:not(:empty),.turn:not(:has(.response)) .citation"
        ).first.wait_for()
        self.ready()
        elapsed = perf_counter() - start
        assert not self.tab.locator("#error").inner_text(), self.tab.locator(
            "#error"
        ).inner_text()
        assert (
            self.events[0]["event"] == "evidence" and self.events[-1]["event"] == "done"
        )
        info = self.events[0]["source"]
        c.save(self.folder / (name + "-opening.json"), info)
        counts = dict(
            state=info["status"],
            proposed=info.get("proposed"),
            entry=info.get("title"),
            lookup_s=info["lookup_s"],
            elapsed=elapsed,
            drawings=0,
            complete=False,
        )
        done = self.events[-1]
        card = self.tab.locator(".turn").last
        if info["status"] == "opened":
            assert self.events[1]["event"] == "reading"
            page, raw, n = evidence(card, self.tab, info)
            (self.folder / (name + "-rows.eqg")).write_bytes(raw)
            chat = next(iter(self.server.tabs.values()))[1]
            record, assets = chat.last.export(self.server.model)
            exchange.save(self.folder / name, record, assets)
            assert assets["page.png"] == page and (record["path"] == "vision") == (
                view == "picture"
            )
            assert (
                record["text"] == done["answer"]["text"]
                and record["stop"] == done["answer"]["stop"]
            )
            preview = card.locator(".strip").get_attribute("src")
            assert b64decode(preview.split(",")[1]) == assets["answer.png"]
            assert len(self.events) == 3 + len(chat.last.result.answer.decisions)
            for step, event in zip(
                chat.last.result.answer.decisions, self.events[2:-1], strict=True
            ):
                assert (
                    event["event"] == "mark"
                    and event["boundary"] == step.boundary
                    and len(step.surface) == event["count"]
                )
                if event["image"] is not None:
                    assert b64decode(event["image"]) == exchange.preview(step.surface)
            if done["answer"]["cells"]:
                receipt = self.download("Save answer · EQG", name + "-answer.eqg")
                assert receipt.read_bytes() == assets["answer.eqg"]
            counts.update(
                drawings=n,
                complete=done["answer"]["complete"],
                stop=record["stop"],
                decisions=done["answer"]["count"],
            )
        else:
            assert done["miss"] and not done.get("answer")
            assert not card.locator(".response").count()
        self.screenshot(name)
        print("submitted", name, info["status"], round(elapsed, 3), flush=True)
        return counts

    def study(self):
        out = {}
        extra = {}
        for name, _, q, view in TRIAL:
            out[name] = self.consult(name, q, view)
            if name == "water" and self.tab.locator("#followBox").is_visible():
                assert self.tab.locator("#follow").is_checked()
                next_turn = self.submit("follow", FOLLOW)
                assert (
                    next_turn.result.follow
                    and next_turn.result.reused > 0
                    and next_turn.page is not None
                )
                extra["follow"] = dict(
                    reused=next_turn.result.reused, stop=next_turn.result.answer.stop
                )
        self.reset()
        q = self.submit("unassisted", TRAIN)
        assert q.page is None and not q.result.follow and q.result.reused == 0
        assert not self.tab.locator(".citation").count()
        extra["unassisted"] = dict(stop=q.result.answer.stop)
        self.tab.set_viewport_size({"width": 390, "height": 815})
        self.tab.goto(self.url + "?lang=zh")
        self.ready()
        self.screenshot("mobile")
        assert not self.errors and self.tab.evaluate(
            "document.documentElement.scrollWidth<=innerWidth"
        )
        c.save(self.folder / "records.json", out)
        public = {}
        for name, heading, _, view in TRIAL:
            page = self.server.books.parent.book.lookup(heading)
            v = out[name]
            public[name] = {
                k: x for k, x in v.items() if k not in ("proposed", "entry")
            }
            public[name].update(
                presentation=view,
                listed=page is not None,
                correct=bool(page and page.head == v["entry"]),
            )
        return dict(
            cases=public,
            other=extra,
            correct=sum(x["correct"] for x in public.values()),
            available=sum(x["listed"] for x in public.values()),
            stops=sum(x["complete"] for x in public.values()),
        )


def visit(reader, folder):
    with app.Room(0, reader) as server:
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    tab = browser.new_page(
                        viewport={"width": 1080, "height": 930}, accept_downloads=True
                    )
                    return Browser(tab, server, folder).study()
                finally:
                    browser.close()
        finally:
            server.shutdown()
            t.join()


def run(pin, base):
    clock = c.start()
    cv2.setNumThreads(1)
    if SPEC != pin or RESULT.exists() or DEST.exists():
        raise ValueError("Check earlier browser state")
    text = c.check(s.E / "visits.md", pin).read_text()
    assert all("| " + h + " | " + v + " | " + q + " |" in text for _, h, q, v in TRIAL)
    old = c.read(standard.E / "room/predict.json", base)
    c.verify(old["bindings"])
    from .read import CODES

    files = {
        **old["bindings"],
        str(s.E / "visits.md"): pin,
        str(standard.E / "room/predict.json"): base,
        str(reference_book.RECEIPT): reference_book.PRIOR,
        **c.pins(
            [
                Path("equisymbol/book_chat.py"),
                s.R / "visit.py",
                *[c.M / (n + ".py") for n in CODES],
                *[
                    Path("equisymbol/book_chat_ui") / n
                    for n in ("books.js", "books.css")
                ],
            ]
        ),
    }
    c.verify(files)
    s.W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "outputs"
        folder.mkdir()
        with job(0.78) as owner:
            assert tuple(owner.gpus) == (0,)
            begin = device.tick()
            initial = energy(owner.gpus)
            model = runtime.load(
                "predict", device=owner.device, expected=old["model"]["adapter"]
            )
            assert old["model"] == model.about
            surface.partner()
            with consult.Books(model, expanded=True) as reader:
                ready = device.tick()
                result = visit(reader, folder)
                about = reader.about
            done = device.tick()
            final = energy(owner.gpus)
            gpu = dict(
                load_s=ready - begin,
                total_s=done - begin,
                peak=torch.cuda.max_memory_allocated(),
                initial=initial,
                final=final,
                whole_board_j=device.difference(initial, final),
            )
            assert gpu["peak"] <= 19 << 30
        private = {
            str(p.relative_to(folder)): c.sha(p)
            for p in folder.rglob("*")
            if p.is_file()
        }
        c.verify(files)
        folder.rename(DEST)
    print(
        "checked",
        c.save(
            RESULT,
            dict(
                bindings=files,
                model=about,
                files=private,
                gpu=gpu,
                cost=c.cost(clock),
                **result,
            ),
        ),
        result["correct"],
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
