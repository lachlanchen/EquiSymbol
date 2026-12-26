"""Test a resident local checkpoint through its loopback interface.

The four questions use published interface examples. They are separate from
the course and have no role in model assessment. Keep generated content local.
"""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import json
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol.lesson_room import Edition
from research.glyph_page import browser as old
from . import study as s
from .study import c


def exercise(page, root, edition):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    get = page.locator

    def ready():
        get("#reset:enabled").wait_for()
        assert not errors, errors
        if text := get("#notice").inner_text():
            raise RuntimeError(text)

    def submit(question, arm, *, follow=False):
        if not get("#settings").is_visible():
            get("#options").click()
        get("#arm").select_option(arm)
        get("#limit").fill("96")
        if arm == "local":
            assert get("#sight").is_checked() and get("#sight").is_disabled()
            assert edition.weights[:8] in get("#device").inner_text()
        else:
            assert not get("#followbox").is_visible()
        if follow:
            get("#follow").check()
        elif get("#followbox").is_visible():
            get("#follow").uncheck()
        get("#options").click()
        get("#query").fill(question)
        get("#send:enabled").click()
        ready()
        serial = len(results)
        raw = page.evaluate("async () => await window.lastReading")
        final = json.loads(raw.strip().splitlines()[-1])
        assert final["event"] == "done"
        item = final["answer"]
        assert item["arm"] == arm
        trace = item["trace"]
        if arm == "local":
            assert (
                trace["sha256"] == edition.weights
                and trace["local"] == edition.public()
            )
            assert (trace["reused"] > 0) == follow
        else:
            assert "local" not in trace
        mark = b64decode(item["stream"], validate=True)
        tile = b64decode(item["png"], validate=True)
        ink = old.reading.opaque(mark)
        with Image.open(BytesIO(tile)) as im:
            assert old.print_run.recover(im, trace["boxes"]) == ink
        assert ink.fingerprint == item["hash"]
        for suffix, value in [("eqg", mark), ("png", tile), ("json", raw.encode())]:
            (root / f"answer-{serial}.{suffix}").write_bytes(value)
        results.append(
            dict(
                question=c.digest(question.encode()),
                arm=arm,
                follow=follow,
                stop=item["stop"],
                complete=item["complete"],
                stream=c.digest(mark),
                png=c.digest(tile),
                turn=c.digest(raw.encode()),
                len=len(ink),
                article=trace.get("mark_stream") is not None,
            )
        )
        page.screenshot(path=str(root / f"screen-{serial}.png"), full_page=True)

    ready()
    assert get("#arm").input_value() == "local"
    results = []
    get("#file").set_input_files(str(old.DOC.resolve()))
    get(".ink-views summary").wait_for()
    ready()
    submit(old.CELL, "local")
    submit("Write that number in Chinese.", "local", follow=True)
    submit(old.CELL, "original")
    submit(old.CELL, "local")
    assert results[0]["stream"] == results[3]["stream"]
    get("#reset").click()
    ready()
    assert not get("#sheet").is_visible()
    submit(old.SAY, "local")
    assert [x["article"] for x in results] == [True, True, True, True, False]
    return results


def main(terminal, recount, directory, port="8198"):
    record = s.read("terminal", terminal)
    s.read("recount", recount)
    edition = Edition.open(s.STATE, pin=record["summary"]["receipt"])
    out = Path(directory)
    out.mkdir(mode=0o700)
    with sync_playwright() as test:
        browser = test.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            view = browser.new_page(
                viewport=dict(width=1390, height=978), locale="en-US"
            )
            view.set_default_timeout(60000)
            view.add_init_script("""(() => {
                const go = window.fetch.bind(window);
                window.fetch=async (path,opts) => {
                    const response=await go(path,opts);
                    if(path==="/turn" && JSON.parse(opts.body).op==="write")
                        window.lastReading = response.clone().text();
                    return response;
                }
            })();""")
            view.goto("http://127.0.0.1:" + str(int(port)) + "/")
            timings = exercise(view, out, edition)
        finally:
            browser.close()
    report = dict(
        recount=recount,
        terminal=terminal,
        edition=edition.public(),
        cases=timings,
        bindings=c.pins(
            list(
                map(
                    Path,
                    [
                        "research/local_lessons/client.py",
                        "equisymbol/lesson_room.py",
                        "equisymbol/learn_pages.py",
                        "equisymbol/glyph_table.py",
                        "research/glyph_page/browser.py",
                        "ilm-classroom-files.txt",
                    ],
                )
            )
            + [old.DOC]
        ),
    )
    print(c.save(out / "browser.json", report))


if __name__ == "__main__":
    main(*sys.argv[1:])
