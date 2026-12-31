"""Verify the browser's glyphs, downloaded answers and reuse at two viewport sizes."""

import json
from pathlib import Path
import sys
from time import perf_counter

from playwright.sync_api import sync_playwright

from research.visual_desk.browser import Probe, URL, unpack, information
from research.visual_desk.held import source, start
from . import replay, PATH
from .replay import c, s, reader


def submit(probe):
    with probe.tab.expect_response(lambda r: r.url == URL + "/answer") as event:
        probe.click("submit")
    last = json.loads(probe.body(event.value).splitlines()[-1])
    assert "result" in last, last.get("error")
    data = last["result"]
    probe.box("result").wait_for()
    probe.box("overlay").wait_for()
    probe.check()
    assert data["reader"] == reader.KEY and data["release"] == reader.PIN
    if data["action"] == "declined":
        assert probe.box("ink").is_hidden() and probe.box("usepage").is_hidden()
        assert "answer" not in data["strips"]
        return data, {}
    probe.box("ink img").wait_for()
    slot = data["strips"]["answer"]
    assert (
        probe.box("ink img").evaluate("e=>e.src.split(',')[1]")
        == data["blobs"][slot["png"]]
    )
    files = {}
    for ext, k in (("EQG", "packet"), ("PNG", "png")):
        files[ext] = probe.down(ext)
        assert c.digest(files[ext]) == slot[k]
    return data, files


def run(probe, cases, root):
    if root:
        root.mkdir()
    logs = []
    for item in cases:
        kind, meta, page, q = item[:4]
        start(probe, reader.KEY, page)
        source(probe, "askbox", q)
        data, files = submit(probe)
        r = replay.verify(data, item)
        logs.append(
            dict(
                group=kind,
                view=r["view"],
                answer=r["answer"],
                display=r["display"],
                page=r["page"],
                question=r["question"],
                action=r["action"],
                seconds=r["seconds"],
                downloads=len(files),
                matched=True,
            )
        )
        if root is None:
            continue
        name = f"{kind}-{meta['view']}-{meta['i']+1}"
        for k, raw in files.items():
            (root / (name + "." + k.lower())).write_bytes(raw)
        if kind == "zh" and meta["view"] == "pictured":
            probe.snap(root / (name + "-screen.png"))
            if meta["i"] == 5:
                probe.click("usepage")
                probe.type("askbox", "页面上的数字是什么？")
                again, _ = submit(probe)
                b, _ = unpack(again)
                new = again["strips"]["page"]
                assert (
                    b[new["packet"]] == files["EQG"] and not again["offered_previous"]
                )
                logs.append(
                    dict(
                        group="zh",
                        view="reuse",
                        action=again["action"],
                        page=new["packet"],
                        matched=True,
                        seconds=again["seconds"],
                    )
                )
    return logs


def main(pid, pin, tag):
    assert tag.isalnum() and __debug__
    check = s.read("application", pin)
    assert (
        check["verified"]
        and check["check"] == reader.VERIFIED
        and check["requests"] == 1194
    )
    s.file(check, replay.TRACE)
    root = s.W / ("browser-" + tag)
    root.mkdir(mode=0o700)
    tick = perf_counter()
    bind = c.pins(
        [
            *replay.ASSETS,
            PATH / "browser.py",
            "equisymbol/day/server.py",
            s.path("application"),
            "research/visual_desk/held.py",
            *(
                Path("equisymbol/day/static") / k
                for k in ("lens.html", "lens.js", "lens.css", "leaf.js")
            ),
        ]
    )
    before = information(pid)
    assert before["memory.max"] <= 10 << 30
    panel = list(replay.cases(reader.VERIFIED, True))
    assert len(panel) == 24 and {x[1]["corpus"] for x in panel[:6]} == {"switch"}
    controls, live = {}, {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for device in ("desktop", "phone"):
                for collection, items, where in (
                    (controls, panel[:6], None),
                    (live, panel[6:], root / device),
                ):
                    probe = Probe(b, False, device == "phone")
                    try:
                        collection[device] = run(probe, items, where)
                    finally:
                        probe.close()
                assert len(controls[device]) == 6 and len(live[device]) == 19
                print(device, len(controls[device]), len(live[device]), flush=True)
        finally:
            b.close()
    for group in (controls, live):
        for a, b in zip(group["desktop"], group["phone"], strict=True):

            def ignore(d):
                return {k: v for k, v in d.items() if k != "seconds"}

            assert ignore(a) == ignore(b)
    c.verify(bind)
    summary = dict(
        application=pin,
        initial=before,
        terminal=information(pid),
        bindings=bind,
        controls=controls,
        demonstration=live,
        verified=True,
        elapsed=perf_counter() - tick,
        files={
            str(p.relative_to(root)): c.sha(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
    )
    print(c.save(root / "result.json", summary), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
