"""A real two-tab session over a shared GPU. Store private hashes and screenshots."""

from base64 import b64decode
from io import BytesIO
import json
import os
import sys
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol.lesson_room import Edition
from research.glyph_page import browser as old
from research.local_lessons import client, study
from research.passage import browser as sheets
from research.visual_dialogue import common as c

WORK = c.HOME / "one-reader"
BOOK = WORK / "book"
PUBLISHED = c.BASE / "one-reader"
PIN = "d5775ca9b1dce5694f0a5a58e90e26b84600ecd78417389e5d46a763cc7585dc"
PAGES = [old.A, old.DOC, old.B]
FIRST = c.BASE / "passage" / "first"
SECOND = FIRST.with_name("second")

CAPTURE = r"""(()=>{
const original=window.fetch.bind(window);
window.fetch=async (path,opts)=>{
 const response=await original(path,opts);
 if(path==="/turn") {
  const kind=JSON.parse(opts.body).op;
  if(kind==="write"||kind==="passage") window.lastReading=response.clone().text();
  if(kind==="find") window.lastSelection=response.clone().text();
 }
 return response;
};
})();"""


def setup():
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if WORK.is_symlink() or WORK.stat().st_mode & 0o077:
        raise PermissionError(WORK)
    BOOK.mkdir(exist_ok=True)
    for n, p in enumerate(PAGES):
        f = BOOK / f"page-{n+1}.png"
        if not f.exists():
            os.link(p, f)
        c.check(f, c.sha(p))
    assert len(list(BOOK.iterdir())) == 3
    check = c.read(PUBLISHED / "installation.json", PIN)
    c.verify(check["bindings"])
    print(BOOK)


def tab(b, port, issues):
    page = b.new_page(viewport={"width": 1390, "height": 978}, locale="en-US")
    page.on("pageerror", lambda e: issues.append(str(e)))
    page.set_default_timeout(75000)
    page.add_init_script(CAPTURE)
    page.goto(f"http://127.0.0.1:{int(port)}/")
    page.locator("#device.ready").wait_for()
    return page


def readings(p, out, issues):
    q = p.locator
    totals = {}

    def ready():
        q("#reset:enabled").wait_for()
        if msg := q("#notice").inner_text():
            raise RuntimeError(msg)
        assert not issues, issues

    def options(arm, illustrate=False):
        q('[data-mode="' + ("illustrate" if illustrate else "ask") + '"]').click()
        if not q("#settings").is_visible():
            q("#options").click()
        q("#arm").select_option(arm)
        q("#limit").fill("96")
        if illustrate:
            q("#alphabet").check()
        if q("#autobook").is_visible():
            q("#autobook").uncheck()
        if q("#followbox").is_visible():
            q("#follow").uncheck()
        q("#options").click()

    def issue(name, question, button="send", expect=None):
        q("#query").fill(question)
        p.evaluate("window.lastReading=null;")
        t = perf_counter()
        q("#" + button + ":enabled").click()
        ready()
        raw = p.evaluate("async () => await window.lastReading")
        elapsed = perf_counter() - t
        finish = json.loads(raw.strip().splitlines()[-1])
        assert finish["event"] == "done"
        r = finish["answer"]
        trace = r["trace"]
        assert r["arm"] != "local" and "local" not in trace
        target = out / name
        target.mkdir()
        (target / "turn.jsonl").write_text(raw)
        if name == "horse":
            assert trace["alphabet"]["frame"] == "page"
            trace = trace["answer"]
        stream = b64decode(r["stream"], validate=True)
        strip = b64decode(r["png"], validate=True)
        visible = old.reading.opaque(stream)
        assert visible.fingerprint == r["hash"]
        with Image.open(BytesIO(strip)) as im:
            assert old.print_run.recover(im, trace["boxes"]) == visible
        (target / "answer.eqg").write_bytes(stream)
        (target / "answer.png").write_bytes(strip)
        record = dict(
            arm=r["arm"],
            complete=r.get("complete"),
            stop=r.get("stop"),
            question=c.digest(question),
            seconds=elapsed,
            physical=c.digest(strip),
            stream=c.digest(stream),
            cells=len(visible),
        )
        if expect:
            assert r["arm"] == "plane" and r["route"] == "passage"
            assert (expect / "answer.eqg").read_bytes() == stream and (
                expect / "answer.png"
            ).read_bytes() == strip
            for key, file in (
                ("view", "view.png"),
                ("page", "sheet.png"),
                ("decisions", "decisions.eqg"),
            ):
                assert (
                    b64decode(r["reading"][key], validate=True)
                    == (expect / file).read_bytes()
                )
            record["same_as_standalone"] = True
        if name == "book":
            q("button.matches").last.wait_for()
            lookup = p.evaluate("async () => await window.lastSelection")
            meta = json.loads(lookup.strip().splitlines()[-1])
            (target / "search.json").write_text(lookup)
            data = meta["search"]
            assert data["documents"] == len(PAGES)
            record["book"] = dict(
                pages=len(PAGES),
                selected=data["selected"],
                table=2,
                sha=c.digest(lookup),
            )
        if name == "horse":
            # The original selection is data, not a drawing inferred from text.
            drawings = (
                b64decode(r["drawings"], validate=True) if "drawings" in r else b""
            )
            record["drawings"] = len(old.reading.opaque(drawings)) if drawings else 0
            record["drawing_packet"] = c.digest(drawings)
            (target / "selections.eqg").write_bytes(drawings)
            record["same_as_standalone"] = (
                c.BASE / "glyph-page/examples/horse/answer.eqg"
            ).read_bytes() == stream
        p.screenshot(path=str(target / "screen.png"), full_page=True)
        totals[name] = record
        print(name, r["arm"], r.get("stop"), str(r.get("text"))[:75], flush=True)

    ready()
    q("#paste_page").click()
    q("#passage_text").fill(sheets.paper_input(FIRST / "source/page/glyphs.eqg"))
    q("#set_page").click()
    ready()
    for label, path in (("first", FIRST), ("second", SECOND)):
        issue(
            label,
            sheets.paper_input(path / "source/question/glyphs.eqg"),
            "read_span",
            path,
        )
    q("#reset").click()
    ready()
    options("ink")
    issue("book", old.CELL, "lookup")
    q("#reset").click()
    ready()
    options("original", True)
    issue("horse", old.DRAW)
    return totals


def follow(terminal, recount, tag, port="8198"):
    if not tag.isalnum():
        raise ValueError("A new private run name is required")
    setup()
    fit = study.read("terminal", terminal)
    study.read("recount", recount)
    edition = Edition.open(study.STATE, pin=fit["summary"]["receipt"])
    target = WORK / tag
    target.mkdir(mode=0o700)
    course = target / "course"
    course.mkdir()
    errors = []
    t = perf_counter()
    with sync_playwright() as test:
        b = test.chromium.launch(headless=True, args=["--disable-gpu"])
        handles = []
        try:
            handles.append(tab(b, port, errors))
            results = client.exercise(handles[0], course, edition)
            handles.append(tab(b, port, errors))
            other = readings(handles[1], target, errors)
            assert not errors
            p = handles[0]
            # Inspect the first tab after the other tab used a different writer.
            assert p.locator("#arm").input_value() == "local"
            assert p.locator("#query").input_value() == ""
            p.locator("#reset").click()
            p.locator("#reset:enabled").wait_for()
            assert not p.locator("#notice").inner_text() and not errors
        except BaseException:
            for i, p in enumerate(handles):
                p.screenshot(path=str(target / f"interrupted-{i}.png"), full_page=True)
            raise
        finally:
            b.close()
    files = {
        str(v.relative_to(target)): c.sha(v) for v in target.rglob("*") if v.is_file()
    }
    bindings = c.pins(
        [
            *PAGES,
            PUBLISHED / "installation.json",
            "research/verify_serve.py",
            "research/glyph_page/browser.py",
            "research/local_lessons/client.py",
            "research/passage/browser.py",
        ]
    )
    print(
        c.save(
            target / "verified.json",
            dict(
                browser="chromium",
                tabs=len(handles),
                elapsed=perf_counter() - t,
                messages=errors,
                terminal=terminal,
                recount=recount,
                edition=edition.public(),
                course=results,
                other=other,
                private=files,
                bindings=bindings,
            ),
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["setup"]:
        setup()
    else:
        follow(*sys.argv[1:])
