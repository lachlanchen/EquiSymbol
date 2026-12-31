"""Can a second model receive a question with an unnamed object in the middle?"""

from base64 import b64decode, b64encode
from time import perf_counter
import json
import os
import re
import sys

from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from equisymbol import linked_question as link, reading_switch as sw
from equisymbol.day import reader
from research.day.browser import verify_bounds
from research.visual_desk.browser import Probe, information, URL
from research.visual_desk.held import source, start
from research.visual_dialogue import common as c
from . import browser as plain

DESIGN = "68ae972e541f03eff53b4de2424edf8b1ee19893ebef902ce8bf1e84ae284089"
ZH = c.BASE / "retained-answers/example/zh"
OLD = c.BASE / "return-value/desk/desktop/zh-pictured-3.eqg"
DIGEST = "d36bd7529c70bed0c98034dd5f27e0524f184a6c9860e008e665d6a20f7ac8a6"


def prompts(value):
    yield (
        "number",
        value,
        "Write this number in English words. [",
        "] Give only the words.",
        0,
    )
    drawings = link.marks(plain.OLD.read_bytes())
    assert len(drawings) == 2
    for number in (1, 2):
        raw = (
            plain.OLD.read_bytes()
            if number == 2
            else link.packet(Folio(drawings.cells[:number]))
        )
        assert link.marks(raw).cells == drawings.cells[:number]
        yield (
            f"drawing{number}",
            raw,
            "How many drawings are between the brackets? [",
            "] Reply with a digit.",
            number,
        )
    yield (
        "word",
        link.packet(link.marks("water")),
        "Translate this English word to Chinese. [",
        "]",
        0,
    )


def grade(key, value):
    literal = (value or "").strip()
    if key == "number":
        return re.sub(r"[\s-]+", " ", literal.lower().strip(". ")) in (
            "one hundred nine",
            "one hundred and nine",
        )
    return literal == {"word": "水", "drawing1": "1", "drawing2": "2"}[key]


def download(tab, name):
    with tab.expect_download() as event:
        tab.get_by_text("answer." + name, exact=True).click()
    return event.value.path().read_bytes()


def deliver(d, raw, left, right, held, path):
    if not held:
        d.click("clear")
        source(d, "askbox", raw)
    d.click("compose" if held else "join-file")
    plain.watch(d, link.marks(raw))
    d.box("before-ink").fill(left)
    d.box("after-ink").fill(right)
    should = link.insert(left, raw, right)
    stream = plain.watch(d, link.marks(should.packet))
    assert stream == should.packet
    cells = link.marks(stream)
    assert cells.cells[should.start : should.stop] == link.marks(raw).cells
    info = json.loads(d.tab.evaluate("()=>window.__deskRead"))["result"]
    assert info["from_packet"] == c.digest(raw)
    view = b64decode(d.box("joined-ink img").evaluate("e=>e.src.split(',')[1]"))
    assert info["strip"]["png"] == c.digest(view)
    path.with_suffix(".eqg").write_bytes(stream)
    path.with_suffix(".png").write_bytes(view)
    d.tab.screenshot(path=str(path) + "-editor.png")
    d.click("ask-join")
    d.box("window").wait_for(state="hidden")
    d.tab.wait_for_selector("#attachments .chip")
    assert (
        d.tab.locator(".returned").count() == 0
        and d.tab.locator("#attachments .chip").count() == 1
    )
    assert not d.tab.input_value("#ask")
    return stream


def reply(d, path, query, count):
    t = d.tab
    begin = perf_counter()
    with t.expect_response(lambda r: r.url == URL + "/answer") as event:
        t.click("#send")
    resp = event.value
    assert resp.request.post_data_json == dict(
        mode="ask",
        question=dict(kind="pixels", data=b64encode(query).decode("ascii")),
        page=None,
        history=[],
    )
    items = [json.loads(row) for row in d.body(resp).splitlines()]
    assert "result" in items[-1], items[-1].get("error")
    assert all("partial" in row for row in items[:-1])
    v = items[-1]["result"]
    t.wait_for_selector(".returned .stamp")
    elapsed = perf_counter() - begin
    assert not t.locator("#note").is_visible()
    verify_bounds(t)
    answer = v["reading"]["reply"]
    assert v["mode"] == "ask" and v["model"] == "8b"
    assert "Qwen3-VL-8B" in t.locator(".returned .stamp").inner_text()
    details = answer["details"]
    assert details["source"] is None and details["questions"] == 1
    assert details["question"] == sw.card(sw.observe(query).marks)
    assert details["question"]["sha"] == c.digest(query)
    assert details["question"]["unidentified"] == count
    assert details["photos"] == len(details["image_sizes"]) == int(count > 0)
    t.screenshot(path=str(path) + "-chat.png")
    saved = None
    if answer["answer"]:
        t.click(".returned .glyphs")
        t.wait_for_selector("#inside .frame img")
        raw, frame = download(t, "eqg"), download(t, "png")
        img = v["images"]["answer"]
        assert img["sha"] == c.digest(frame) and frame == b64decode(img["png"])
        assert answer["answer"]["sha"] == c.digest(raw) and raw == b64decode(img["eqg"])
        storage = sw.observe(raw).marks
        assert (
            sw.card(storage) == answer["answer"]
            and sw.spelling(storage) == answer["text"]
        )
        assert storage.ink.strip_labels() == link.marks(raw, limit=len(storage.ink))
        path.with_suffix(".eqg").write_bytes(raw)
        path.with_suffix(".png").write_bytes(frame)
        t.click("#close")
        saved = raw
    assert not d.errors, d.errors
    print(
        path.name,
        details["photos"],
        answer["stop"],
        repr(answer["text"])[:110],
        flush=True,
    )
    return dict(
        model=v["model"],
        timed_seconds=elapsed,
        chunks=len(items) - 1,
        first_ms=v["first_ms"],
        generate_ms=v["generate_ms"],
        request=c.digest(query),
        reply=answer,
    ), saved


def exercise(d, folder):
    folder.mkdir()
    t = d.tab
    t.set_default_timeout(120000)
    start(d, reader.KEY, (ZH / "page.png").read_bytes())
    source(d, "askbox", (ZH / "q3.png").read_bytes())
    a, number = plain.submit(d, reader.KEY, reader.PIN, folder / "native")
    assert number == OLD.read_bytes() and c.digest(number) == DIGEST
    rows = {}
    for key, middle, before, after, count in prompts(number):
        (folder / (key + "-inside.eqg")).write_bytes(middle)
        question = deliver(
            d, middle, before, after, key == "number", folder / (key + "-question")
        )
        record, out = reply(d, folder / (key + "-reply"), question, count)
        record["inside"] = c.digest(middle)
        record["correct"] = grade(key, record["reply"]["text"])
        if not t.locator("#read-ink").is_visible():
            t.click("#toggle")
        t.click("#read-ink")
        d.ready()
        d.click("clear")
        record["reopened"] = False
        if out and len(sw.observe(out).marks.ink) <= 256:
            source(d, "askbox", out)
            d.click("join-file")
            reopened = plain.watch(d, link.marks(out))
            assert link.marks(reopened) == link.marks(out)
            record["resaved_sha256"] = c.digest(reopened)
            record["identical_container"] = out == reopened
            d.click("join-cancel")
            record["reopened"] = True
        rows[key] = record
    return dict(native=a, writer=rows)


def main(pid, tag):
    assert tag.isalnum()
    tick = c.start()
    os.umask(0o077)
    assert int(c.cost(tick)["memory.max"]) <= 7 << 30
    root = plain.ARCHIVE / ("companion-" + tag)
    root.mkdir(parents=True)
    pins = c.pins(
        [
            c.check(plain.PUB / "companion.md", DESIGN),
            c.check(OLD, DIGEST),
            plain.OLD,
            ZH / "page.png",
            ZH / "q3.png",
            "tools/ilm-link",
            "equisymbol/linked_question.py",
            "equisymbol/reading_switch.py",
            "research/day/browser.py",
            "research/visual_desk/browser.py",
            "research/visual_desk/held.py",
            plain.HERE / "browser.py",
            plain.HERE / "writer.py",
            *(
                plain.UI / (n + ".py")
                for n in ("server", "questions", "reader", "desk", "visual", "workbook")
            ),
            *(
                plain.UI / "static" / (n + "." + e)
                for n in ("composer", "lens", "day")
                for e in ("js", "css")
            ),
            *(
                plain.UI / "static" / (n + ".html")
                for n in ("index", "lens", "composer")
            ),
        ]
    )
    before = information(pid)
    assert before["memory.max"] <= 20 << 30
    rows = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for view in ("desktop", "phone"):
                d = Probe(b, True, view == "phone")
                try:
                    rows[view] = exercise(d, root / view)
                finally:
                    d.close()
        finally:
            b.close()
    c.verify(pins)
    saved = dict(
        rows=rows,
        bindings=pins,
        reader=reader.KEY,
        pin=reader.PIN,
        before=before,
        after=information(pid),
        resources=c.cost(tick),
        files={
            str(p.relative_to(root)): c.sha(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
        verified=True,
        elapsed=perf_counter() - tick[0],
    )
    print(c.save(root / "result.json", saved), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
