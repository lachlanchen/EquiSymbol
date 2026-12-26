"""Exercise the loopback reader and hash the visible replies before any interpretation."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import json
import os
import sys
from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol import language
from equisymbol.visual_dialogue import print_run, reading
from research.glyph_page.browser import CELL, DOC, sha
from research.visual_dialogue import common as c
from . import study as s

ROOT = Path("evidence/stream-v1/passage")
PIN = "9eb528ddbe10b993b95d67c4c9a18e07f750871983aac43f114238f0de1ba771"


def paper_input(name):
    return reading.restore({"glyphs.eqg": name.read_bytes()}).spelling()


def replay(p, folder):
    g = p.locator
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    results = {}

    def ready():
        g("#reset:enabled").wait_for()
        assert not errors, errors
        if msg := g("#notice").inner_text():
            raise ValueError(msg)

    def sample(name):
        p.evaluate(
            "async () => {await document.fonts.ready; await Promise.all(Array.from(document.images).filter(i=>i.src).map(i=>i.decode().catch(()=>{})))}"
        )
        assert p.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth + 1"
        )
        assert p.evaluate(
            """() => Array.from(document.querySelectorAll('.picker button'))
              .filter(b => b.offsetWidth).every(b => {
                const line = document.createRange();
                line.selectNodeContents(b);
                return line.getClientRects().length === 1 && b.scrollWidth <= b.clientWidth+1;
              })"""
        )
        p.screenshot(
            path=str(folder / (name + ".png")), animations="disabled", full_page=True
        )

    def ask(name, query, *, match=None):
        if query is not None:
            g("#query").fill(query)
        action = "#read_span:enabled" if match else "#send:enabled"
        g(action).click()
        ready()
        msg = p.evaluate("async () => await window.recordedTurn")
        done = json.loads(msg.strip().splitlines()[-1])
        assert done["event"] == "done"
        reply = done["answer"]
        case = folder / name
        case.mkdir()
        c.save(case / "raw.json", done)
        assert name not in results
        eqg = b64decode(reply["stream"], validate=True)
        visible = language.see(eqg).glyphs
        assert visible.fingerprint == reply["hash"]
        png = b64decode(reply["png"], validate=True)
        with Image.open(BytesIO(png)) as img:
            assert print_run.recover(img, reply["trace"]["boxes"]) == visible
        (case / "answer.png").write_bytes(png)
        (case / "answer.eqg").write_bytes(eqg)
        record = results[name] = dict(
            arm=reply["arm"],
            text=reply.get("text"),
            stop=reply["stop"],
            seconds=reply["seconds"],
            answer=sha(png),
            packet=sha(eqg),
            complete=reply["complete"],
        )
        if match:
            assert not done["follow"] and reply["route"] == "passage"
            expected = ROOT / match
            spec = json.loads((expected / "reply.json").read_text())
            for key, f in (
                ("page", "sheet.png"),
                ("view", "view.png"),
                ("decisions", "decisions.eqg"),
            ):
                raw = b64decode(reply["reading"][key], validate=True)
                (case / f).write_bytes(raw)
                assert raw == (expected / f).read_bytes()
            assert (
                png == (expected / "answer.png").read_bytes()
                and eqg == (expected / "answer.eqg").read_bytes()
            )
            assert all(
                spec[k] == reply["trace"]["answer"][k]
                for k in (
                    "feedback",
                    "stop",
                    "text",
                    "instruction",
                    "spacing",
                    "size",
                    "shown",
                    "sheet",
                )
            )
            record.update(
                reference=match,
                exact_replay=True,
                decisions=c.sha(case / "decisions.eqg"),
            )
        print(name, record["stop"], record["text"], flush=True)

    ready()
    assert not g("#read_span").is_visible()
    g("#paste_page").click()
    g("#set_page").click()
    g(".paste-paper .problem").wait_for()
    assert g("#passage_text").is_visible()
    page = paper_input(ROOT / "first/source/page/glyphs.eqg")
    g("#passage_text").fill(page)
    sample("paste")
    g("#set_page").click()
    ready()
    g("#read_span:visible").wait_for()
    for day in ("first", "second"):
        ask(day, paper_input(ROOT / day / "source/question/glyphs.eqg"), match=day)
    g(".reading-page summary").last.click()
    sample("both")
    g("#qfile").set_input_files(
        str((ROOT / "second/source/question/glyphs.eqg").resolve())
    )
    ready()
    g("#qattachment").wait_for()
    ask("glyphs", None, match="second")
    # Use the application's own returned packet as a new page.
    g(".output").last.get_by_role("button", name="Use as source", exact=True).click()
    ready()
    ask(
        "readback",
        "Translate the two displayed characters into English. Give only the translation.",
    )
    sample("translated")
    g("#reset").click()
    ready()
    assert not g("#sheet").is_visible()
    ask(
        "bus",
        "The last bus leaves at 8:40 p.m. on Friday. What time is that in 24-hour notation? Give just the time.",
    )
    sample("bus")
    g("#reset").click()
    ready()
    g("#file").set_input_files(str(DOC.resolve()))
    ready()
    g(".ink-views summary").wait_for()
    if not g("#settings").is_visible():
        g("#options").click()
    g("#arm").select_option("ink")
    g("#limit").fill("96")
    g("#options").click()
    ask("table", CELL)
    sample("table")
    g("#language").click()
    p.set_viewport_size(dict(width=390, height=844))
    sample("narrow")
    assert g("#paste_page").inner_text() == "粘贴短文"
    return results


def main(port, destination):
    os.umask(0o077)
    folder = Path(destination)
    folder.mkdir(mode=0o700)
    report = c.read(ROOT / "verify.json", PIN)
    assert report["passed"]
    for day in ("first", "second"):
        c.check(ROOT / day / "reply.json", report["verified"][day]["reply"])
        info = json.loads((ROOT / day / "reply.json").read_text())
        c.verify({str(ROOT / day / f): v for f, v in info["files"].items()})
    with sync_playwright() as driver:
        b = driver.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            p = b.new_page(viewport=dict(width=1390, height=978), locale="en-US")
            p.set_default_timeout(45000)
            p.add_init_script("""(() => {
              const fetch = window.fetch.bind(window);
              window.fetch=async (path,opts) => {
                const response=await fetch(path,opts);
                if (path==="/turn" && ["write","passage"].includes(JSON.parse(opts.body).op))
                  window.recordedTurn=response.clone().text();
                return response;
              }
            })();""")

            def capture():
                p.screenshot(path=str(folder / "interrupted.png"), full_page=True)

            try:
                p.goto("http://127.0.0.1:" + str(int(port)) + "/")
                p.locator("#device.ready").wait_for()
                results = replay(p, folder)
            except Exception:
                capture()
                raise
        finally:
            b.close()
    paths = [
        Path(v[1:]) for v in Path("ilm-together-files.txt").read_text().splitlines()
    ]
    bindings = c.pins(
        [
            *paths,
            Path("ilm-together-files.txt"),
            s.R / "browser.py",
            ROOT / "browser-plan.md",
            DOC,
        ]
    )
    files = {
        str(p.relative_to(folder)): c.sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p.name != "raw.json"
    }
    h = c.save(
        folder / "result.json",
        dict(
            results=results,
            files=files,
            bindings=bindings,
            install=len(paths),
            release=PIN,
        ),
    )
    print("verified", h, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
