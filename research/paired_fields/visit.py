"""Replay original mixed note requests, then return to a text question."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import sys

import cv2
import torch
from playwright.sync_api import sync_playwright

from equisymbol import reading as api, stream_room
from equisymbol.visual_dialogue import reading
from radial.ilm.tokens import vocabulary
from research.public_reader import screen
from . import individual as s
from .study import M, R, W, c, ARMS, LIMIT, begin, read, close, plan

INPUT = c.BASE / "mixed-reading" / "examples"
NOTES = ("en-notes", "en-reversed", "zh-notes", "zh-reversed")
FOLLOW = "Using those two notes, give only the two Saturday evening destinations in picture order."
OUT = W / "visit"


class Demo(screen.Session):
    def run(self, arm):
        self.tab.locator("details:has(#limit) summary").click()
        self.tab.select_option("#limit", str(LIMIT))
        self.tab.locator("details:has(#limit) summary").click()

        def ask(name, text=None, on=False):
            assert self.tab.input_value("#limit") == str(LIMIT)
            turn = self.ask(name, text)
            chat = next(iter(self.server.tabs.values()))[1]
            paired = bool(getattr(chat.stream, "paired", False))
            if paired != (on and arm != "public"):
                raise ValueError("The conversation selected a different update")
            self.rows[name].update(
                paired=paired, reused=turn.result.reused, follow=turn.result.follow
            )
            return turn

        for name in NOTES:
            path = INPUT / (name + "-input.eqg")
            self.upload("question", path)
            q = ask(name, on=True)
            if (
                reading.opaque(path.read_bytes()) != q.question.glyphs
                or self.rows[name]["route"] != "inline"
            ):
                raise ValueError("Note was changed or lost")
            if name == "en-notes" and self.tab.is_checked("#follow"):
                later = ask("later", FOLLOW, on=True)
                if not later.result.follow or not later.result.reused:
                    raise ValueError("Missing history")
            self.reset()
        typed = ask("typed", screen.EN)
        packet = self.download("Save question", "typed-input.eqg")
        self.reset()
        self.upload("question", packet)
        again = ask("glyphs")
        self.reset()
        tokens = self.out / "tokens.json"
        tokens.write_text(
            json.dumps(dict(vocabulary="native", ids=vocabulary().encode(screen.EN)))
        )
        self.upload("question", tokens)
        third = ask("tokens")
        if not (
            typed.question == again.question == third.question
            and typed.result.answer.record()
            == again.result.answer.record()
            == third.result.answer.record()
        ):
            raise ArithmeticError("Alternate input forms disagreed")
        if self.errors:
            raise ValueError("Page error")
        return self.rows


def run(pin):
    tick = begin("browser", 20)
    solo = read("individual-result", pin)
    entry = read("individual", solo["individual"])
    _, _, chosen, weights = s.select(solo["result"], entry["protocol"])
    if (
        chosen != solo["candidate"]
        or weights != entry["weights"]
        or entry["result"] != solo["result"]
    ):
        raise ValueError("Wrong source for browser trial")
    if OUT.exists():
        raise FileExistsError(OUT)
    files = plan(
        R / "visit.py",
        R / "individual.py",
        M / "two_pictures.py",
        M / "mixed.py",
        M / "session.py",
        "equisymbol/reading.py",
        "equisymbol/stream_room.py",
        "research/public_reader/screen.py",
        *(INPUT / (key + "-input.eqg") for key in NOTES),
        *(
            f
            for d in ("reading_ui", "interleaved_ui")
            for f in sorted((Path("equisymbol") / d).glob("*"))
            if f.is_file()
        ),
    )
    cv2.setNumThreads(1)
    records = {}
    with TemporaryDirectory(dir=W) as tmp:
        output = Path(tmp) / "checks"
        output.mkdir()
        with api.open_reader(
            device="0", model="public"
        ) as owner, sync_playwright() as engine:
            browser = engine.chromium.launch(
                headless=True, args=["--disable-gpu", "--disable-background-networking"]
            )
            try:
                for arm in ARMS:
                    root = output / arm
                    root.mkdir()
                    reader = s.reader(owner, arm, weights)
                    with stream_room.Room(0, reader) as server:
                        thread = Thread(target=server.serve_forever)
                        thread.start()
                        try:
                            tab = browser.new_page(
                                viewport=dict(width=1120, height=860),
                                accept_downloads=True,
                            )
                            records[arm] = Demo(tab, server, root).run(arm)
                            tab.close()
                        finally:
                            server.shutdown()
                            thread.join()
                    del reader
            finally:
                browser.close()
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Above GPU ceiling")
        for arm in ARMS:
            for k in ("typed", "glyphs", "tokens"):
                for filename in ("answer.png", "answer.eqg"):
                    if c.sha(output / arm / k / filename) != c.sha(
                        output / "public" / k / filename
                    ):
                        raise ArithmeticError("Ordinary answer changed")
        evidence = {
            str(x.relative_to(output)): c.sha(x)
            for x in sorted(output.rglob("*"))
            if x.is_file()
        }
        output.rename(OUT)
    close(
        "browser",
        tick,
        bindings=files,
        individual=pin,
        edition=solo["selected"],
        peak=peak,
        observations=records,
        files=evidence,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
