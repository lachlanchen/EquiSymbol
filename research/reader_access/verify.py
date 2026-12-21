"""Verify the same glyph stream through the three user interfaces."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
import sys
import subprocess

import cv2
from PIL import Image
from io import BytesIO
import torch
from playwright.sync_api import sync_playwright

from equisymbol import reading, page_room
from equisymbol.visual_dialogue import reading as ink
from radial.ilm.tokens import vocabulary, Pieces
from research.visual_dialogue import common as c
from research.follow_ink.study import start, E as PRIOR
from research.follow_ink import screen

E = c.BASE / "reader-access"
W = c.HOME / "reader-access"
APP = Path("equisymbol")
NOTE = APP / "sight_ui/examples/train-page-0.png"
CASES = (
    (
        "Leave the blue cases at gate 12. Move the green cases to gate 37.",
        "Which gate is for the green cases?",
        "37",
    ),
    (
        "Leave the blue cases at gate 37. Move the green cases to gate 12.",
        "Which gate is for the green cases?",
        "12",
    ),
    ("值班表：周一在南门，周二在东门。", "周二在哪里值班？", "东门"),
    ("值班表：周一在东门，周二在南门。", "周二在哪里值班？", "南门"),
)
LIMIT = 64
BEGIN = "In the note "
END = " where did Li Ming go on Saturday morning?"
NEXT = "Where did Li Ming go in the morning, according to "
LAST = "? Give the city only."


def terminal(folder, model, opt):
    p, q, _ = CASES[0]
    args = [
        "--model",
        model,
        "--device",
        "0",
        "--text",
        q,
        "--page-text",
        p,
        "--out",
        str(folder),
        "--limit",
        str(LIMIT),
        *opt,
    ]
    before = perf_counter()
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "equisymbol.reading", *args],
        check=True,
        stdout=subprocess.PIPE,
        timeout=500,
    )
    wall = perf_counter() - before
    data = c.read(folder / "reply.json")
    for path, pin in data["files"].items():
        c.check(folder / path, pin)
    if str(folder / "answer.eqg").encode() not in proc.stdout:
        raise ValueError("The terminal returned a different file")
    return data, wall


def serialized(value):
    """Use the same representation for Python tuples and JSON arrays."""
    return json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False)


def same(a, b):
    # Deliberately exclude clocks, the tool reporting them and per-run metadata.
    for k in ("text", "answer", "stop", "prompt_positions", "path", "inputs"):
        if serialized(a[k]) != serialized(b[k]):
            raise ValueError(f"Changed {k}")
    for k in (
        "answer.eqg",
        "answer.png",
        "decisions.eqg",
        "decisions.png",
        "question/glyphs.eqg",
    ):
        if a["files"][k] != b["files"][k]:
            raise ValueError(f"Changed {k}")
    if a["files"].get("page.png") != b["files"].get("page.png"):
        raise ValueError("Changed page pixels")


def compact(r):
    return {k: r[k] for k in ("text", "stop", "path", "files", "prompt_positions")}


def library(reader, command, out):
    rows = {}
    for i, (p, q, ans) in enumerate(CASES):
        for visual in (False, True):
            name = str(i) + ("-pictured" if visual else "-typed")
            start = perf_counter()
            reply = reader.read(q, page=p, sight=visual, limit=LIMIT)
            wall = perf_counter() - start
            data = reply.save(out / name)
            if (
                ink.folder(out / name / "question") != reply.turn.question
                or ink.folder(out / name / "page") != reply.turn.page
            ):
                raise ValueError("Cannot recover original input")
            if ink.opaque((out / name / "answer.eqg").read_bytes()) != reply.glyphs.ink:
                raise ValueError("Changed visible answer")
            rows[name] = dict(
                **compact(data),
                seconds=wall,
                complete=reply.complete,
                exact=bool(
                    reply.complete
                    and reply.text is not None
                    and reply.text.strip() == ans
                ),
            )
            if i == 0 and not visual:
                same(data, command)
                qids = reader.model.proc.tokenizer.encode(q, add_special_tokens=False)
                for name, value in (
                    ("partner", Pieces.partner(list(qids))),
                    ("native", Pieces.native(vocabulary().encode(q))),
                    ("marks", ink.folder(out / name / "question")),
                ):
                    other = reader.read(value, page=p, limit=LIMIT)
                    record = other.save(out / name)
                    same(record, data)
                    if serialized(record.get("attention")) != serialized(
                        data.get("attention")
                    ):
                        raise ValueError("Changed visual path")
                    rows[name] = compact(record)
    return rows


class Screen(screen.Screen):
    def turn(self, name, q=None):
        return self.ask(name, q)

    def click(self, button):
        self.tab.locator(".turn").last.get_by_role(
            "button", name=button, exact=True
        ).click()

    def independent(self):
        follow = self.tab.locator("#follow")
        if follow.is_checked():
            follow.uncheck()

    def choose(self, layer, index, name):
        tab = self.tab
        tab.locator(".turn").last.locator(".choose-ink").click()
        pane = tab.locator("#pickInk")
        pane.locator("select:enabled").select_option(layer)
        pane.locator(".pick-grid button").nth(index).click()
        tab.locator("#reuseInk:enabled").wait_for()
        if pane.evaluate("e=>e.scrollWidth>e.clientWidth+1"):
            raise ValueError("Clipped picker")
        tab.screenshot(path=self.out / (name + "-select.png"))
        tab.click("#reuseInk")
        pane.wait_for(state="hidden")
        tab.locator(".miniature").first.wait_for()

    def compare(self, tag, value):
        r = self.reader.read(value, limit=LIMIT)
        actual = r.save(self.out / (tag + "-direct"))
        same(actual, c.read(self.out / tag / "reply.json"))
        return actual

    def inspect(self, first):
        tab = self.tab
        tab.set_default_timeout(30000)
        tab.locator("#limit").evaluate(
            "(s,k)=>s.add(new Option(String(k),String(k),true,true))", LIMIT
        )
        self.enter(CASES[0][0])
        a = self.turn("page", CASES[0][1])
        same(c.read(self.out / "page/reply.json"), first)
        if not len(a.glyphs.ink):
            raise ValueError("No output mark to reuse")
        self.independent()
        tab.fill("#question", "Read this mark ")
        self.choose("answer", 0, "answer")
        b = self.turn("letter")
        saved = self.reader.compose("Read this mark ", a.glyphs.ink.cells[0])
        if b.question != saved:
            raise ValueError("Changed first answer mark")
        self.compare("letter", saved)

        self.reset()
        tab.fill("#question", BEGIN)
        tab.locator("#inlineFile").set_input_files(NOTE)
        tab.locator(".miniature").first.wait_for()
        tab.locator("#question").press("End")
        tab.locator("#question").press_sequentially(END)
        q = self.turn("before")
        raw = NOTE.read_bytes()
        if q.question != self.reader.compose(BEGIN, raw, END):
            raise ValueError("Original image not preserved")
        self.independent()
        tab.fill("#question", NEXT)
        self.choose("question", len(self.reader.ingest(BEGIN).glyphs), "question")
        tab.locator("#question").press("End")
        tab.locator("#question").press_sequentially(LAST)
        repeated = self.turn("after")
        wanted = self.reader.compose(NEXT, raw, LAST)
        if repeated.question != wanted:
            raise ValueError("Changed selected pixels")
        self.compare("after", wanted)
        self.reset()
        self.upload("page", NOTE)
        paper = self.turn("original", "Where did Li Ming go on Saturday morning?")
        scan = ink.folder(self.out / "original/page")
        src = Image.open(BytesIO(raw)).convert("RGB")
        if (
            not scan.positions
            or scan.assets() != paper.page.assets()
            or src.tobytes() != scan.picture().tobytes()
        ):
            raise ValueError("Lost photographed page content")
        self.ready()
        return dict(rows=self.rows, positions=len(scan.positions), actual_regions=True)


def visit(reader, folder, first):
    with page_room.Room(0, reader) as srv:
        t = Thread(target=srv.serve_forever)
        t.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = browser.new_page(
                        viewport={"width": 1120, "height": 900}, accept_downloads=True
                    )
                    return Screen(tab, srv, folder, reader, reader).inspect(first)
                finally:
                    browser.close()
        finally:
            srv.shutdown()
            t.join()


def validate(model, pin, policy, acceleration):
    c.check(E / "protocol.md", policy)
    parent = c.read(PRIOR / "browser.json", pin)
    if model == "page" and not (
        parent["passed"] and parent["edition"] in {"write", "follow"}
    ):
        raise ValueError("Page reader unavailable")
    if model not in ("public", "page") or acceleration not in ("ordinary", "replay"):
        raise ValueError("Choose the measured edition")
    dest = E / (model + ".json")
    final = W / model
    if dest.exists() or final.exists():
        raise FileExistsError("An earlier comparison exists")
    tick = start("reader-access-" + model, budget=20)
    files = [
        Path("research/reader_access/verify.py"),
        E / "protocol.md",
        NOTE,
        PRIOR / "browser.json",
        "research/public_reader/screen.py",
        "research/follow_ink/screen.py",
        *[
            APP / (k + ".py")
            for k in (
                "reading",
                "reading_room",
                "page_room",
                "stream_room",
                "print_choice",
                "setup_reader",
            )
        ],
        *[
            p
            for d in ("interleaved_ui", "reading_ui")
            for p in (APP / d).iterdir()
            if p.suffix in (".js", ".css", ".html")
        ],
        *sorted((APP / "visual_dialogue").glob("*.py")),
    ]
    bound = c.pins(files)
    W.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    graph = acceleration == "replay"
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "examples"
        folder.mkdir()
        record, cli_s = terminal(folder / "cli", model, ["--replay"] if graph else [])
        start_time = perf_counter()
        with reading.open_reader(device="0", model=model, replay=graph) as reader:
            torch.cuda.synchronize()
            loaded = perf_counter() - start_time
            basics = library(reader, record, folder)
            live = visit(reader, folder, record)
            about = reader.model.about
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Exceeded GPU ceiling")
        hashes = {
            str(k.relative_to(folder)): c.sha(k)
            for k in sorted(folder.rglob("*"))
            if k.is_file()
        }
        c.verify(bound)
        folder.rename(final)
    c.save(
        dest,
        dict(
            bindings=bound,
            model=model,
            about=about,
            acceleration=acceleration,
            browser=live,
            library=basics,
            cli=compact(record),
            cli_s=cli_s,
            peak_bytes=peak,
            restore_s=loaded,
            cost=c.cost(tick),
            samples=hashes,
        ),
    )
    print(model, c.sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "pin", "policy", "acceleration"):
        p.add_argument(name)
    validate(**vars(p.parse_args()))
