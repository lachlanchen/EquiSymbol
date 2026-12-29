"""Drive the installed foreground client. Public fixtures, single live session."""

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import monotonic

from PIL import Image
from playwright.sync_api import sync_playwright

from radial.ilm.tokens import vocabulary
from equisymbol.document_eye import conversation, library, room, pages
from research.document_eye import check_local as older, examples as x, browser as reader
from . import study as t, layout
from .study import c

PIN = "f1858cbfb4cd75ad61142a0e70867684b9a1acf3794da0e49635d8a41b8eccb9"
STAGE = "workstation"
ROOT = "http://127.0.0.1:8269/"
ART = t.A / "browser"
CASES = {
    "notice": "8909f0a6a8567998ae0b0d7a4ca748cfed0783a2090d7f754ac31f6ebbaf76c7",
    "edit": "ff66f3d89c56dcc00c7d93f44dc82dad2f2b1848b05b90a10d097c204bf2b4ba",
}


def open_tab(browser, issues, mobile=False):
    tab = browser.new_page(
        viewport=dict(width=398, height=865)
        if mobile
        else dict(width=1400, height=920),
        locale="zh-CN" if mobile else "en-US",
        accept_downloads=True,
    )
    tab.on("pageerror", lambda exc: issues.append(str(exc)))
    tab.on(
        "request",
        lambda req: None
        if req.url.startswith((ROOT, "blob:", "data:"))
        else issues.append("off-host"),
    )
    tab.on(
        "console", lambda msg: issues.append(msg.text) if msg.type == "error" else None
    )
    tab.set_default_timeout(30000)
    assert tab.goto(ROOT).ok
    tab.locator("#send:enabled").wait_for()
    assert tab.locator("#action").input_value() == "discuss"
    return tab


def capture(tab, path):
    tab.evaluate("() => document.fonts.ready")
    tab.wait_for_function(
        "()=>[...document.images].every(i=>!i.getAttribute('src')||(i.complete && i.naturalWidth>0))"
    )
    tab.wait_for_timeout(250)
    layout.audit(tab)
    assert tab.evaluate(
        "() => ['scroll','compose'].every(id=>{let s=document.getElementById(id);return s.scrollWidth<=s.clientWidth+1})"
    )
    tab.screenshot(path=path, full_page=True, animations="disabled")


def click(tab, *, fresh=False):
    count = tab.locator("#thread article").count()
    with tab.expect_response(
        lambda r: r.url in (ROOT + "book", ROOT + "read"), timeout=210000
    ) as request:
        tab.locator("#send").click()
    res = request.value
    raw = res.json()
    assert res.ok and not raw.get("error"), (res.status, raw.get("error"))
    tab.locator("#send:enabled").wait_for()
    assert tab.locator("#thread article").count() == count + 1
    r = raw["record"]
    assets = {k: b64decode(v, validate=True) for k, v in raw["files"].items()}
    assert r["sha256"] == {k: pages.sha(data) for k, data in assets.items()}
    for k, v in assets.items():
        if k.endswith(".eqg"):
            reader.packet(v)
    if r["mode"] == "discuss":
        assert bool(raw["continuation"]) == r["ready"]
        assert r["route"] == "vision"
        assert r["follow"] == bool(r["reused"]) and r["follow"] != fresh
        conversation.replay(r, {k: assets[k] for k in conversation.CORE})
        for label in ("question", "page"):
            if label + ".png" in assets:
                with Image.open(BytesIO(assets[label + ".png"])) as pic:
                    assert pages.identity(pic) == r[label]["rgb"]
            if label + ".eqg" in assets:
                assert (
                    reader.packet(assets[label + ".eqg"]).fingerprint
                    == r[label]["fingerprint"]
                )
    return raw, assets


def issue(
    tab,
    request=None,
    *,
    kind="text",
    page=None,
    mode="discuss",
    number=None,
    reset=True,
):
    if reset:
        tab.locator("#reset").click()
        tab.locator("#action").select_option(mode)
    if page is not None:
        tab.locator("#page").set_input_files(page)
    if number:
        tab.locator("#number").fill(str(number))
    if kind == "file":
        tab.locator("#qfile").set_input_files(request)
    elif kind == "keep":
        tab.locator("article .actions button").last.click()
        assert tab.locator("#format").input_value() == "file"
    else:
        tab.locator("#format").select_option(kind)
        tab.locator("#words").fill(request)
    return click(tab, fresh=reset)


def stale(tab, key):
    x = tab.request.post(
        ROOT + "read",
        headers={"Origin": ROOT[:-1], "Content-Type": "application/json"},
        data=json.dumps(
            dict(
                room="follow",
                continuation=key,
                question=dict(kind="text", value="continue"),
            )
        ),
    )
    assert x.ok and x.json() == {"error": "expired"}


def run(browser, work, issues):
    tab = open_tab(browser, issues)
    system = tab.request.get(ROOT + "room").json()
    assert system["about"]["writer"] and system["about"]["shelf"] and system["books"]
    capture(tab, work / "home.png")
    cards = {}
    pages_seen = {}

    def links(record, files):
        if "page.png" in files:
            assert record["page"]
            src = pages.photo(files["page.png"])
            pages_seen[record["page"]["rgb"]] = src
        if not record.get("links"):
            return
        if "trace" not in record:
            assert record["links"]["status"] in ("unsupported", "page_limit")
            return
        trace = record["trace"]
        img = pages_seen[record["page"]["rgb"]]
        assert pages.identity(img) == record["links"]["page"]
        if trace["sites"]:
            cells = reader.packet(files["marks.eqg"])
            assert len(cells) == len(trace["sites"]) == len(trace["rectangles"])
            for cell, box in zip(cells.cells, trace["rectangles"], strict=True):
                actual = cell.original().convert("RGB")
                piece = img.crop(tuple(box))
                assert piece.size == actual.size and piece.tobytes() == actual.tobytes()
            room.runtime.verify(
                files["marks.eqg"], files["marks.png"], trace["cuts"], cells
            )
            assert "matches.png" in files
        else:
            assert "marks.eqg" not in files

    def logged(tag, value):
        assert tag not in cards
        raw, assets = value
        record = raw["record"]
        if record["mode"] == "discuss":
            links(record, assets)
        cards[tag] = dict(seconds=raw["seconds"], record=record)
        print(
            tag,
            record["mode"],
            record.get("answer", record.get("reply", {})).get("stop"),
            flush=True,
        )
        return record, assets, raw["continuation"]

    q = x.TRANSLATE
    text, blobs, _ = logged("typed", issue(tab, q))
    title = text["answer"]["visible"]
    qpath = work / "question.eqg"
    qpath.write_bytes(blobs["question.eqg"])
    assert "answer" in text
    # The original visual output becomes the next pictured question at the UI.
    tab.locator("#fresh").click()
    copied, _, _ = logged("use", click_keep(tab))
    assert copied["question"]["fingerprint"] == title
    for kind, value in [
        ("ids", " ".join(map(str, vocabulary().encode(q)))),
        ("glyphs", qpath),
        ("photo", work / "question.png"),
    ]:
        if kind == "photo":
            value.write_bytes(blobs["question.png"])
        item, _, _ = logged(
            kind, issue(tab, value, kind="ids" if kind == "ids" else "file")
        )
        if kind == "glyphs":
            assert item["question"]["fingerprint"] == text["question"]["fingerprint"]

    for n, name in enumerate(CASES):
        picture = x.DESK / "sources" / (name + ".png")
        vkey = pages.identity(pages.photo(picture.read_bytes()))
        history = None
        for j, q in enumerate((x.SCHEDULE[0], "在哪个厅？", "老师是谁？")):
            label = f"{name}-{j}"
            if j and not history:
                cards[label] = dict(unavailable=True)
                continue
            prior = history
            item, assets, history = logged(
                label, issue(tab, q, page=None if j else picture, reset=not j)
            )
            assert item["number"] == j + 1 and item["page"]["rgb"] == vkey
            if prior:
                stale(tab, prior)
            if not j and not n:
                capture(tab, work / "timetable.png")
                with tab.expect_download() as save:
                    tab.locator('a[download="written.eqg"]').first.click()
                assert Path(save.value.path()).read_bytes() == assets["written.eqg"]
            if j == 2:
                capture(tab, work / (name + ".png"))

    item, files, _ = logged(
        "select", issue(tab, x.SCHEDULE[0], page=older.NOTICE, mode="extract")
    )
    cards["select"]["independent"] = reader.quoted(
        older.NOTICE, item["evidence"], files
    )
    for i in range(2):
        q, answer, correct = older.QUESTIONS[i]
        item, files, _ = logged(
            f"paper-{i}",
            issue(tab, q, page=older.ARTICLE, number=correct if i else None),
        )
        addr = item["citation"]
        assert addr["pdf"] == older.PRINT and addr["count"] == 16
        raw = next(
            im
            for k, im in enumerate(library.photos(older.ARTICLE.read_bytes()), 1)
            if k == addr["number"]
        )
        assert pages.identity(raw) == item["page"]["rgb"] == addr["rgb"]
        if i:
            assert addr["number"] == correct and addr["rank"] is None
        else:
            capture(tab, work / "paper.png")
    for kind in ("auto", "illustrate"):
        item, files, _ = logged(kind, issue(tab, x.ILLUSTRATE, mode=kind))
        drawings = files.get("drawings.eqg")
        cards[kind]["drawings"] = len(reader.packet(drawings)) if drawings else 0
        if kind == "illustrate":
            capture(tab, work / "dictionary.png")
            if drawings:
                key = reader.packet(drawings).fingerprint
                path = work / "history.eqg"
                path.write_bytes(drawings)
                question, _, _ = logged("drawings", issue(tab, path, kind="file"))
                assert question["question"]["fingerprint"] == key

    for route in ("desk", "library"):
        assert tab.goto(ROOT + route).ok
        assert tab.request.get(ROOT + "model").json() == system["about"]
    tab.close()
    phone = open_tab(browser, issues, True)
    assert phone.locator("html").get_attribute("lang") == "zh"
    mobile, _, _ = logged("phone", issue(phone, x.SCHEDULE[0], page=older.NOTICE))
    capture(phone, work / "phone.png")
    phone.locator("#reset").click()
    phone.close()
    return system, cards


def click_keep(tab):
    tab.locator("article .actions button").last.click()
    assert tab.locator("#format").input_value() == "file"
    return click(tab, fresh=True)


def totals(cards):
    def active(row):
        return row.get("record", {}).get("answer", dict(text=None, valid=False))

    def match(item, expected, numeric=False):
        ans = active(item)
        return reader.score(ans["text"], expected, ans["valid"], numeric)

    times = {
        key: match(cards[key], x.PAIRS[i][j], j == 0)
        for i, tag in enumerate(CASES)
        for j in range(3)
        for key in [f"{tag}-{j}"]
    }
    comparable = {
        k: active(cards[k])["visible"] == active(cards["typed"])["visible"]
        for k in ("glyphs", "ids", "photo")
    }
    papers = []
    for i, (_, answer, page) in enumerate(older.QUESTIONS[:2]):
        row = cards[f"paper-{i}"]
        papers.append(
            dict(
                page=page,
                match=row["record"]["citation"]["number"] == page,
                **match(row, answer, i == 1),
            )
        )
    return dict(
        timetables=times,
        strict=sum(r["strict"] for r in times.values()),
        manuscripts=papers,
        phone=match(cards["phone"], x.PAIRS[0][0], True),
        matches_typed_visible=comparable,
        translation=active(cards["typed"])["text"],
        historical_forms={k: cards[k]["drawings"] for k in ("auto", "illustrate")},
    )


def main():
    tick, bind = t.begin(
        STAGE,
        c.check(t.A / "workstation.md", PIN),
        t.R / "browser.py",
        t.R / "layout.py",
        *x.runtime_files(),
        t.S / "anchors.py",
        t.z.R / "examples.py",
        t.z.R / "check_local.py",
        t.z.R / "browser.py",
        "tools/ilm",
        *[
            t.S / f
            for f in (
                "room.py",
                "room.js",
                "room.css",
                "room.html",
                "books.py",
                "session.py",
            )
        ],
        *[c.check(x.DESK / "sources" / (k + ".png"), v) for k, v in CASES.items()],
        c.check(older.ARTICLE, older.PRINT),
    )
    assert room.manifest()
    assert (
        Path.home().joinpath(".local/bin/ilm").resolve() == Path("tools/ilm").resolve()
    )
    assert not ART.exists()
    problems = []
    with TemporaryDirectory(dir=t.W) as p, sync_playwright() as pw:
        folder = Path(p)
        start = monotonic()
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            about, cards = run(browser, folder, problems)
        finally:
            browser.close()
        seconds = monotonic() - start
        assert not problems, problems
        expected = {
            "home",
            "timetable",
            "paper",
            "notice",
            "edit",
            "phone",
            "dictionary",
        }
        files = {}
        for name in expected:
            page = folder / (name + ".png")
            if page.exists():
                with Image.open(page) as pic:
                    pic.verify()
                files[page.name] = page.read_bytes()
        assert "home.png" in files and "timetable.png" in files and "phone.png" in files
        result = totals(cards)
        print(result, flush=True)
        ART.mkdir()
        digests = {}
        for name, blob in sorted(files.items()):
            target = ART / name
            digests[str(target)] = c.install(target, lambda f: f.write(blob))
        c.verify(digests)
        records = t.A / "workstation-responses.json"
        # Only public inputs go through the client. Never export the list of installed book names.
        recordkey = c.save(records, cards)
        c.check(records, recordkey)
        t.issue(
            STAGE,
            tick,
            bind,
            seconds=seconds,
            files=digests,
            records=recordkey,
            summary=result,
            engine=about["about"],
            volumes=len(about["books"]),
            console=problems,
            requests=len(cards),
            browser_requests=sum("record" in r for r in cards.values()),
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
