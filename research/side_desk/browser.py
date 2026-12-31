"""Test the optional two-sided correction with received glyphs and physical cuts."""

from pathlib import Path
import json
import sys
from time import perf_counter
from playwright.sync_api import sync_playwright

from research.visual_desk.browser import Probe, information
from research.visual_desk.held import source, start
from research.writing_hands import sheets
from . import replay
from equisymbol.day import surrounding
from .replay import c, s, A as PATH


TEXT = Path("i18n/README.zh-Hans.md")
SOURCE = "2dd46d39d802c7fe705bdf8bb2a13df28657fcf8420d7bbc3a95cdcce69cbcb5"
ASK = ("模型从自己写出的字形中读出了几点？", "它把末班车的时间译成了什么语言？")


def printed():
    text = c.check(TEXT, SOURCE).read_text().splitlines()[8]
    assert text.startswith("打开本地阅读器") and text.endswith("细节。")
    return text


def controls(probe, examples):
    matches = []
    for lang, face, kind, idx, page, qs, trial in examples:
        assert not idx
        start(probe, surrounding.KEY, page)
        for j, (q, event) in enumerate(zip(qs, trial["events"], strict=True)):
            source(probe, "askbox", q)
            data, stats = probe.send("archived")
            reply = replay.verify(data, event, j)
            matches.append(
                dict(
                    group=lang,
                    face=face,
                    questions=kind,
                    turn=j,
                    answered=True,
                    matched=reply["matched"],
                    pixels=True,
                    packets=stats["packets"],
                    seconds=stats["seconds"],
                )
            )
    return matches


def demonstration(probe, root):
    text = printed()
    results = []
    root.mkdir()
    for style in ("basic", "kai", "long"):
        out = root / style
        out.mkdir()
        page, spec = sheets.paint(text, style)
        assert not spec["missing"]
        (out / "page.png").write_bytes(page)
        start(probe, surrounding.KEY, page)
        for i, q in enumerate(ASK):
            photo, r = sheets.paint(q, "basic")
            assert not r["missing"]
            name = "first" if i == 0 else "second"
            (out / (name + ".png")).write_bytes(photo)
            source(probe, "askbox", photo)
            data, stats = probe.send(name, out)
            assert data["offered_previous"] == bool(i)
            assert (
                data["release"] == surrounding.CERTIFICATE
                and data["reader"] == surrounding.KEY
            )
            for ext, key in (("EQG", "packet"), ("PNG", "png")):
                assert c.digest(probe.down(ext)) == data["strips"]["answer"][key]
            stats.update(
                style=style,
                kind=data["action"],
                surface=data["strips"]["answer"]["text"],
            )
            results.append(stats)
            probe.snap(out / (name + "-screen.png"))
        # A reply goes back through the same model at the glyph boundary.
        probe.click("usepage")
        probe.type("askbox", "这一页写了什么？")
        check, extra = probe.send("again", out)
        assert not check["offered_previous"] and extra["page"] == stats["answer"]
        extra.update(style=style, kind="reuse")
        results.append(extra)
    return results


def main(pid, pin, tag):
    assert tag.isalnum() and __debug__
    check = s.read("application", pin)
    assert check["verified"] and check["check"] == surrounding.CERTIFICATE
    c.check(TEXT, SOURCE)
    root = s.W / ("browser-" + tag)
    root.mkdir(mode=0o700)
    begin = perf_counter()
    inputs = c.pins(
        [
            *replay.ASSETS,
            PATH / "browser.py",
            "research/visual_desk/held.py",
            "equisymbol/day/server.py",
            *[
                Path("equisymbol/day/static") / n
                for n in (
                    "lens.js",
                    "lens.css",
                    "lens.html",
                    "leaf.js",
                    "composer.js",
                    "composer.css",
                    "composer.html",
                )
            ],
            s.path("application"),
            TEXT,
        ]
    )
    initial = information(pid)
    assert initial["memory.max"] <= 10 << 30
    cases = list(replay.readings(surrounding.CERTIFICATE, True))
    assert len(cases) == 2
    archived = {}
    live = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for device in ("desktop", "phone"):
                probe = Probe(browser, False, device == "phone")
                try:
                    archived[device] = controls(probe, cases)
                    assert len(archived[device]) == 4
                finally:
                    probe.close()
                # New context for the public example. No test case is photographed.
                demo = Probe(browser, False, device == "phone")
                try:
                    live[device] = demonstration(demo, root / device)
                finally:
                    demo.close()
                print(device, len(archived[device]), len(live[device]), flush=True)
        finally:
            browser.close()
    for a, b in zip(live["desktop"], live["phone"], strict=True):
        assert all(
            a[k] == b[k]
            for k in ("answer", "answer_png", "page", "question", "previous", "style")
        )
    assert perf_counter() - begin < 6000
    c.verify(inputs)
    content = {
        str(p.relative_to(root)): c.sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    summary = dict(
        application=pin,
        initial=initial,
        terminal=information(pid),
        bindings=inputs,
        comparison=archived,
        demonstration=live,
        verified=True,
        questions=list(ASK),
        elapsed=perf_counter() - begin,
        files=content,
    )
    (root / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(c.sha(root / "result.json"), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
