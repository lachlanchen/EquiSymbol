"""Verify the foreground reader with uploads, downloads and a second reading."""

from __future__ import annotations

from base64 import b64decode
from pathlib import Path
import json
import sys
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from equisymbol import linked_question as link, paragraph_png as p
from research.question_desk import browser as pair
from research.visual_desk.browser import URL, Probe, information, unpack
from research.visual_desk.held import source, start, denied
from research.visual_desk import books
from research.notice_lessons import application as app
from .pages import PUB, HERE, OLD, c, study, begin, readback

DESK = "84da7b9865112e6b55d191cb23ac3a8d50713f5ffc4ddd7015cbc6ab66fdd617"
DELIVERY = "010b589be3842f961b88bf47d50526506baa6beba16d76c1c867fd482ac52654"


def screen(d):
    image = d.box("ink img")
    image.evaluate("e=>e.decode()")
    return b64decode(image.evaluate("e=>e.currentSrc.split(',')[1]"), validate=True)


def wire(d):
    with d.tab.expect_response(lambda x: x.url == URL + "/answer") as event:
        d.click("submit")
    return json.loads(d.body(event.value).splitlines()[-1])


def read(d, name, item, *, expected=None, case=None):
    print(name, flush=True)
    assert "result" in item, item.get("error")
    result = item["result"]
    d.box("result").wait_for()
    d.box("overlay").wait_for()
    d.check()
    blobs, ink = unpack(result)
    record = dict(
        name=name,
        reader=result["reader"],
        release=result["release"],
        mode=result["action"],
        reopened=result["reopened"],
        seconds=result["seconds"],
        paragraph_s=result["paragraph_s"],
        cells={k: v["packet"] for k, v in result["strips"].items()},
    )
    if result["reopened"]:
        assert str(sum(result["reopened"].values())) in d.box("notes").inner_text()
    if "answer" not in ink:
        assert result["action"] == "declined" and expected is None
        assert d.box("paragraph-tools").is_hidden()
        return record, None
    packet = blobs[record["cells"]["answer"]]
    if expected is not None:
        assert packet == expected
    slot = result["strips"]["answer"]
    options = result["paragraphs"]
    assert "14" in options
    for key, pin in options.items():
        b = blobs[pin]
        assert p.INDEX.unpack_from(p._geometry(b))[1] == int(key)
        readback(b, packet, ink["answer"])
    view = screen(d)
    target = options.get("8" if d.phone else "14", options["14"])
    assert view == blobs[target]
    if case:
        d.snap(case / (name + ".png"))
    with d.tab.expect_download() as event:
        d.click("paragraph-save")
    assert event.value.suggested_filename == "EquiSymbol-paragraph.png"
    sheet = event.value.path().read_bytes()
    assert sheet == blobs[options["14"]]
    if case:
        (case / (name + "-paragraph.png")).write_bytes(sheet)
    d.click("paragraph-grid")
    assert screen(d) == blobs[slot["png"]]
    d.click("paragraph-grid")
    assert screen(d) == view
    assert d.down("EQG") == packet and d.down("PNG") == blobs[slot["png"]]
    d.check()
    record.update(
        grid=slot["png"],
        paragraphs=options,
        visible=target,
        marks=slot["marks"],
        unknown=slot["unidentified"],
    )
    return record, sheet


def replay(d, name, key, sheet, question, channel, case=None):
    """The input inferred from a PNG must match the ordinary packet route."""
    run = p.load(sheet)
    packet = link.packet(run)
    obs = {}
    for kind, raw in (("eqg", packet), ("png", sheet)):
        if channel == "page":
            start(d, key, raw)
            source(d, "askbox", question)
        else:
            start(d, key, question)
            source(d, "askbox", raw)
        r, _ = read(d, name + "-" + kind, wire(d), case=case if kind == "png" else None)
        assert r["reopened"] == ({} if kind == "eqg" else {channel: len(run)})
        assert r["cells"][channel] == c.digest(packet)
        obs[kind] = r
    a, b = obs.values()
    for k in ("cells", "mode", "paragraphs", "grid", "reader", "release"):
        assert a.get(k) == b.get(k), k
    return obs


def settings(d, lang):
    lang = "zh-Hans" if lang == "zh" else lang
    if d.box("window").get_attribute("lang") != lang:
        d.click("lang")
    assert d.box("window").get_attribute("lang") == lang


def test_browser(d, folder, archived, pinned, first):
    settings(d, "en")
    assert d.box("model").input_value() == "unified"
    assert {"values", "linked", "history", "quotation"} <= set(
        d.box("model option").evaluate_all("x=>x.map(o=>o.value)")
    )
    log = {}
    for name, _, (page, q), _ in app.article():
        if not name.endswith("photo"):
            continue
        path = "examples/" + name + "/answer.eqg"
        old = c.check(study.A / path, archived["public"][path]).read_bytes()
        start(d, "quotation", page)
        source(d, "askbox", q)
        log[name], sheet = read(d, name, wire(d), expected=old, case=folder)
        if name == "note-2-photo":
            log["notice"] = replay(d, "notice", "quotation", sheet, q, "page", folder)
            start(d, "quotation", sheet[:-8])
            source(d, "askbox", q)
            assert denied(d) == "digest"
            d.click("clear")
            assert d.box("paragraph-save").count() == d.box("ink img").count() == 0
            log["truncated"] = "rejected"
    for name, lang, data, page, q, second, _ in pair.materials():
        if "-print-" not in name:
            continue
        settings(d, lang)

        def prior(key):
            part = "desktop/" + name + "-" + key + ".eqg"
            return c.check(pair.PUB / "desk" / part, pinned["files"][part]).read_bytes()

        start(d, "values", page)
        source(d, "askbox", q)
        log[name], sheet = read(d, name, wire(d), expected=prior("first"), case=folder)
        joined = link.packet(link.marks(prior("question")))
        # Form the new question from the downloaded raster and the two printed fragments.
        assert link.marks(joined).cells == (
            link.marks(data["before"]).cells
            + p.load(sheet).cells
            + link.marks(data["after"]).cells
        )
        ask = p.dump(link.marks(joined))
        ca = replay(d, name + "-second", "values", ask, second, "question", folder)
        assert ca["png"]["cells"]["answer"] == c.digest(prior("last"))
        log[name + "-second"] = ca
    settings(d, "en")
    paper = p.dump(link.marks(OLD.read_bytes()))
    assert len(p.load(paper)) == 2
    log["pair"] = replay(d, "forms", "cited", paper, "What is shown?", "page")
    task, scope, ch, packet = first
    response, _ = books.send(d, task, scope, ch)
    book, drawings = read(d, "book", response, expected=packet)
    assert book["unknown"] > 0
    log["book"] = book
    log["reopen_book"] = replay(
        d, "book-again", "cited", drawings, "What is shown?", "page"
    )
    d.click("clear")
    assert d.box("paragraph-save").count() == d.box("ink img").count() == 0
    d.check()
    return log


def first_book():
    # Prior enrolled case order. No search for an accurate reply.
    cases, path = books.ordered()
    with ZipFile(path) as z:
        for (_, scope, ch), (task, expected, grade) in cases.items():
            if ch != "source" or scope != "both_all" or not grade["issued"]:
                continue
            selected = expected["selections"][scope]
            packet = z.read(selected["packet"] + "/history.eqg")
            return task, scope, ch, packet
    raise AssertionError("Missing book reply")


def main(pid, packet_check, tag):
    assert tag.isalnum()
    t, b = begin()
    result = c.read(PUB / "pages.json", packet_check)
    assert result["verified"] and result["checked"] == 3809
    init = information(pid)
    assert init["memory.max"] <= 10 << 30
    receipts = study.A / "delivery.json"
    answers = pair.PUB / "desk/result.json"
    a, bilingual = c.read(receipts, DELIVERY), c.read(answers, DESK)
    first = first_book()
    ui = Path("equisymbol/day")
    b.update(
        c.pins(
            [
                HERE / "browser.py",
                receipts,
                answers,
                PUB / "pages.json",
                "tools/ilm-menu",
                *[
                    ui / (f + ".py")
                    for f in (
                        "paragraphs",
                        "questions",
                        "visual",
                        "follow",
                        "workbook",
                        "quotation",
                        "server",
                        "reader",
                        "drawings",
                    )
                ],
                *[
                    ui / "static" / (f + "." + ext)
                    for f in ("lens", "composer", "paragraphs")
                    for ext in ("css", "js")
                ],
                ui / "static/lens.html",
                ui / "static/composer.html",
                "research/visual_desk/books.py",
                "research/visual_desk/browser.py",
                "research/visual_desk/held.py",
                "research/question_desk/browser.py",
                "research/notice_lessons/application.py",
            ]
        )
    )
    folder = c.HOME / "paragraph-png" / tag
    folder.mkdir(parents=True)
    screens = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for key in ("desktop", "phone"):
                dev = folder / key
                dev.mkdir()
                d = Probe(browser, False, key == "phone")
                try:
                    screens[key] = test_browser(d, dev, a, bilingual, first)
                finally:
                    d.close()
        finally:
            browser.close()
    finish = information(pid)
    assert screens["desktop"].keys() == screens["phone"].keys()

    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                if k not in ("seconds", "paragraph_s", "visible"):
                    compare(a[k], b[k])
        else:
            assert a == b

    compare(*screens.values())
    c.verify(b)
    files = {
        str(f.relative_to(folder)): c.sha(f) for f in sorted(folder.rglob("*.png"))
    }
    cost = c.cost(t)
    assert cost["wall_s"] < 2700 and cost["memory.swap.peak"] == "0"
    pin = c.save(
        folder / "result.json",
        dict(
            verified=True,
            bindings=b,
            files=files,
            devices=screens,
            cost=cost,
            server=[init, finish],
        ),
    )
    print(tag, len(files), pin, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
