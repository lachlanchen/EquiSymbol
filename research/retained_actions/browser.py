"""Repeat the original two-page demonstrations using the certified extra option."""

from __future__ import annotations

import os
import sys
from time import perf_counter

from playwright.sync_api import sync_playwright

from equisymbol.day import follow
from research.question_desk import browser as ui
from research.visual_dialogue import common as c

from . import study as s


def examples(probe, folder, inputs):
    rows = {}
    folder.mkdir()
    assert probe.box("model").input_value() == follow.KEY
    for name, lang, setup, p, q, after, i in ui.materials():
        if (probe.box("window").get_attribute("lang") == "en") != (lang == "en"):
            probe.click("lang")
        ui.start(probe, follow.KEY, p)
        ui.source(probe, "askbox", q)

        def ask(save, expected=None):
            return ui.submit(probe, follow.KEY, follow.PIN, save, expected)

        a, answer = ask(folder / (name + "-first"))
        assert a["input"] == c.digest(p) and a["query"] == c.digest(q)
        if inputs and isinstance(q, bytes):
            for when, stream in [("first", p), ("ask", q), ("second", after)]:
                (inputs / (name + "-" + when + ".png")).write_bytes(stream)
        rec = rows[name] = dict(first=a, second=None, reopened=None)
        if answer is None:
            continue
        printout = "print" in name
        joined, png = ui.compose(
            probe,
            answer,
            setup["before"],
            setup["after"],
            folder / (name + "-editor.png") if printout else None,
        )
        (folder / (name + "-question.eqg")).write_bytes(joined)
        (folder / (name + "-question.png")).write_bytes(png)
        if probe.box("paper .attachment").is_visible():
            probe.box("paper .remove").click()
        ui.source(probe, "paper", after)
        second, replied = ask(folder / (name + "-last"), joined)
        assert second["input"] == c.digest(after) and second["input"] != a["input"]
        if printout:
            probe.snap(folder / (name + "-answer.png"))
        ui.start(probe, follow.KEY, after)
        ui.source(probe, "askbox", joined)
        check, repeated = ask(None, joined)
        assert repeated == replied
        ui.compare(second, check)
        rec.update(second=second, reopened=check)
        print(name, a["answer"], second["answer"], flush=True)
    return rows


def main(pid, pin, tag):
    t = c.start()
    os.umask(0o077)
    assert tag.isalnum() and int(c.cost(t)["memory.max"]) <= 7 << 30
    release = s.read("application", pin)
    assert (
        release["verified"]
        and release["release"] == follow.PIN
        and release["model"] == follow.METHOD
    )
    assert release["pin"] == follow.VERIFIED
    root = ui.ARCHIVE / tag
    (root / "inputs").mkdir(parents=True)
    bind = c.pins(
        [
            c.check(ui.PUB / "design.md", ui.DESIGN),
            c.check(ui.PUB / "eclipses.json", ui.PIN),
            ui.OLD,
            ui.HERE / "browser.py",
            s.R / "browser.py",
            s.path("application"),
            "tools/ilm-follow",
            "tools/ilm-link",
            "research/answer_transfer/printer.py",
            "research/visual_reading/reserve.py",
            "research/visual_desk/browser.py",
            "research/visual_desk/held.py",
            "equisymbol/linked_question.py",
            *[
                ui.UI / (k + ".py")
                for k in (
                    "follow",
                    "questions",
                    "reader",
                    "surrounding",
                    "styles",
                    "visual",
                    "server",
                    "workbook",
                    "unified_answers",
                )
            ],
            *[
                ui.UI / "static" / (k + "." + suf)
                for k in ("composer", "lens")
                for suf in ("html", "css", "js")
            ],
        ]
    )
    before = ui.information(pid)
    assert before["memory.max"] <= 10 << 30
    rows, drawings = {}, {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for side in ("desktop", "phone"):
                probe = ui.Probe(browser, False, side == "phone")
                try:
                    probe.tab.set_default_timeout(23000)
                    rows[side] = examples(
                        probe,
                        root / side,
                        root / "inputs" if side == "desktop" else None,
                    )
                    drawings[side] = ui.safety(probe, root / side)
                finally:
                    probe.close()
        finally:
            browser.close()
    assert drawings["desktop"] == drawings["phone"]
    assert len(rows["desktop"]) == len(rows["phone"]) == 8
    for name, v in rows["desktop"].items():
        for key, row in v.items():
            ui.compare(row or {}, rows["phone"][name][key] or {})
    scores = ui.grade(rows["desktop"])
    c.verify(bind)
    files = {
        str(f.relative_to(root)): c.sha(f)
        for f in sorted(root.rglob("*"))
        if f.is_file()
    }
    elapsed = perf_counter() - t[0]
    assert elapsed < 1800
    print(scores, flush=True)
    print(
        c.save(
            root / "result.json",
            dict(
                reader=follow.KEY,
                pin=follow.PIN,
                bindings=bind,
                rows=rows,
                drawings=drawings,
                scores=scores,
                files=files,
                before=before,
                after=ui.information(pid),
                resources=c.cost(t),
                verified=True,
                elapsed=elapsed,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
