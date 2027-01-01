"""Verify public screen, typed, native ID and image-only readings in the local app."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from rapidfuzz.distance import Levenshtein

from equisymbol import linked_question as link, paragraph_png, paired_stream
from equisymbol.day import reading_room as room
from research.local_glance import browser as second
from research.paragraph_png import browser as paper
from research.question_desk import browser as eclipse
from research.two_readings import browser as two
from research.visual_desk.browser import URL, Probe, information, unpack
from research.visual_desk.held import source, start
from research.visual_dialogue import common as c

NAME = "reading-room"
ROOT = c.BASE / NAME
WORK = c.HOME / NAME
PROTOCOL = "886da673ece1b76a9af8a882700ea4d6c4a4e3fb9378bd75ea01f36b2425b009"
DRAWINGS = c.BASE / "reopened-answers/desktop.eqg"
SIGNS = "e638a4b8feb73d839ab50608bd663534c02d2b44996d8f3be10ff3aff82823c4"
CALLIGRAPHY = c.BASE / "local-glance/reader/desktop/long/page.png"
LONG = "0c0ad54e83ad2844d55ecab780cf59b60f7ce9feaeb95e469c9e8dfb4f889081"


def sources():
    return c.pins(
        [
            *[
                Path("equisymbol/day/static") / k
                for k in (
                    "marks.js",
                    "marks.css",
                    "paragraphs.js",
                    "paragraphs.css",
                    "lens.js",
                    "lens.html",
                    "lens.css",
                    "leaf.js",
                    "composer.js",
                    "composer.html",
                    "composer.css",
                    "across.js",
                    "across.css",
                )
            ],
            *[
                Path("equisymbol/day") / (k + ".py")
                for k in (
                    "reading_room",
                    "read_cells",
                    "aligned",
                    "unified_answers",
                    "workbook_models",
                    "glance",
                    "paragraphs",
                    "questions",
                    "across",
                    "workbook",
                    "reader",
                    "server",
                    "styles",
                    "visual",
                    "surrounding",
                )
            ],
            "equisymbol/glass_stream.py",
            "equisymbol/paired_stream.py",
            "equisymbol/local_glance.py",
            "equisymbol/stream_camera.py",
            "equisymbol/responsive_page.py",
            "equisymbol/turn_reader.py",
            "equisymbol/page_packets.py",
            "equisymbol/paragraph_png.py",
            "equisymbol/glyphs.py",
            "tests/test_single_page_glyphs.py",
            "tools/equisymbol",
            "research/visual_desk/browser.py",
            "research/visual_desk/held.py",
            "research/paragraph_png/browser.py",
            "research/local_glance/browser.py",
            "research/two_readings/browser.py",
            "research/question_desk/browser.py",
            "research/reading_room/browser.py",
            "research/visual_reading/reserve.py",
            c.check(eclipse.PUB / "eclipses.json", eclipse.PIN),
            c.check(two.ROOT / "books.json", two.BOOK),
            c.check(second.TEXT, second.SOURCE),
            c.check(ROOT / "protocol.md", PROTOCOL),
            c.check(DRAWINGS, SIGNS),
            c.check(CALLIGRAPHY, LONG),
            c.check(c.BASE / "local-glance/check.json", room.SPEC["pin"]),
        ]
    )


def first():
    return {
        lg: (pack, raw, q)
        for _, lg, pack, raw, q, _, n in eclipse.materials()
        if n == 0 and isinstance(raw, bytes)
    }


def key(g):
    pixels = np.frombuffer(g.rgba, "u1").reshape(g.height, g.width, 4)
    i, j = np.nonzero((pixels != 255).any(axis=2))
    if not len(i):
        return None
    p = pixels[i.min() : i.max() + 1, j.min() : j.max() + 1]
    return (*p.shape, p.tobytes())


def check_matches(ink, tables):
    assert set(ink) == set(tables)
    forward = {}
    reverse = {}
    count = Counter()
    for name, f in ink.items():
        for g, k in zip(f.cells, tables[name], strict=True):
            pixels = key(g)
            assert (pixels is None) == (k == 0)
            if k:
                assert forward.setdefault(pixels, k) == k
                assert reverse.setdefault(k, pixels) == pixels
                count[k] += 1
    return dict(
        cells=sum(map(len, ink.values())),
        patterns=len(count),
        repeated=sum(v > 1 for v in count.values()),
    )


def wire(d, action="submit"):
    with d.tab.expect_response(lambda x: x.url == URL + "/answer") as event:
        d.click(action)
    body = event.value.request.post_data_json
    assert set(body) == {"mode", "reader", "page"}
    result = json.loads(d.body(event.value).splitlines()[-1])
    assert "result" in result, result.get("error")
    r = result["result"]
    assert r["reader"] == room.KEY and r["action"] == room.KEY
    assert not r["offered_previous"] and not r["used_previous"] and not r["locations"]
    assert r["release"] == room.SPEC["pin"] and r["question_input"] == "none"
    d.box("result").wait_for(timeout=9500)
    d.box("overlay").wait_for(timeout=9500)
    assert d.box("askbox").is_hidden() and d.box("ask-now").is_visible()
    d.check()
    return r


def inspect(d, root, name, r, expected=None, picture=None, reference=None, save=False):
    # The earlier tool checks "view" against "page" when present. Here the
    # aligned comparison instead uses "answer", including the original errors.
    blobs, ink = unpack({k: v for k, v in r.items() if k != "changed"})
    assert set(ink) == {"answer", "page"} and len(ink["page"]) == len(ink["answer"])
    assert r["changed"] == [
        n
        for n, (a, b) in enumerate(
            zip(ink["page"].cells, ink["answer"].cells, strict=True)
        )
        if a != b
    ]
    assert r["camera_used"] == (picture is not None)
    rep = check_matches(ink, r["same_shape"])
    proposed = r["strips"]["answer"]
    observed = r["strips"]["page"]
    fmt, ans = observed["packet"], proposed["packet"]
    if expected is not None:
        assert r["changed"] == [] and blobs[fmt] == blobs[ans] == expected
    if picture is not None:
        with Image.open(BytesIO(picture)) as im, Image.open(
            BytesIO(blobs[observed["png"]])
        ) as orig:
            assert (
                im.size == orig.size
                and im.convert("RGBA").tobytes() == orig.convert("RGBA").tobytes()
            )
    assert d.down("EQG") == blobs[ans] and d.down("PNG") == blobs[proposed["png"]]
    got = link.marks(blobs[ans], 4096)
    assert got == ink["answer"]
    d.box("export").select_option("page")
    assert d.down("EQG") == blobs[fmt] and d.down("PNG") == blobs[observed["png"]]
    d.box("export").select_option("answer")
    if proposed["unidentified"]:
        assert (
            proposed["text"] is None
            and proposed["addresses"] is None
            and d.box("copy").is_hidden()
        )
    for digest in r.get("paragraphs", {}).values():
        assert paragraph_png.load(blobs[digest]) == got
    if r.get("paragraphs"):
        target = r["paragraphs"]["8" if d.phone and "8" in r["paragraphs"] else "14"]
        assert paper.screen(d) == blobs[target]
    if save:
        d.snap(root / (name + ".png"))
        for k in ("page", "answer"):
            part = r["strips"][k]
            for ext, ref in (("png", "png"), ("eqg", "packet")):
                (root / f"{name}-{k}.{ext}").write_bytes(blobs[part[ref]])
    reference_error = None
    if reference is not None:
        # Every unread letter and literal space counts.
        actual = link.marks(blobs[ans], 4096).cells
        target = link.marks(reference, 4096).cells
        a = [(g.width, g.height, g.rgba) for g in actual]
        b = [(g.width, g.height, g.rgba) for g in target]
        reference_error = Levenshtein.distance(a, b)
    print(name, len(got), reference_error, flush=True)
    return dict(
        name=name,
        input=r["input"],
        altered=len(r["changed"]),
        observed=fmt,
        proposed=ans,
        letters=len(got),
        target_length=None if reference is None else len(target),
        edits=reference_error,
        restored=r["reopened"],
        pictured=picture is not None,
        coverage=rep,
        unidentified=proposed["unidentified"],
        seconds=r["seconds"],
        shape_s=r["shape_s"],
        paragraph_s=r["paragraph_s"],
        cold_s=r["restore_s"],
    )


def cycle(d, r, root):
    start_key = r["same_shape"]["page"][0]
    assert start_key and start_key == r["same_shape"]["answer"][0]
    d.box("next-shape").wait_for()
    sequence = [
        (k, i)
        for k in ("page", "answer")
        for i, a in enumerate(r["same_shape"][k])
        if a == start_key
    ]
    assert sequence[0] == ("page", 0) and len(sequence) > 1
    for field, i in sequence[1:] + sequence[:1]:
        d.click("next-shape")
        d.box("next-shape").wait_for()
        assert d.box("plane").input_value() == field
        assert str(i + 1) + " / " in d.box("address").inner_text()
    d.snap(root / "same-shape.png")
    return len(sequence)


def singleton(d, r):
    seen = Counter(v for field in r["same_shape"].values() for v in field)
    for i, v in enumerate(r["same_shape"]["page"]):
        if v and seen[v] == 1:
            for _ in range(i):
                d.click("after")
            d.box("repeat").wait_for()
            assert not d.box("next-shape").is_visible()
            return i
    raise AssertionError("Missing singleton")


def quoted(d, folder, key, r):
    s, sheet = paper.read(d, key, dict(result=r), case=folder)
    assert sheet
    s["receipt"] = check_matches(unpack(r)[1], r["same_shape"])
    s["text"] = r["strips"]["answer"]["text"]
    s["previous"] = r["used_previous"]
    return s


def run(d, root, docs, books):
    assert d.box("model").input_value() == "unified"
    rows = []
    use = {}
    for lang, (pack, raw, q) in docs.items():
        paper.settings(d, lang)
        script = pack["sources"][0]
        digital = link.packet(link.marks(script, 4096))
        start(d, "unified", script)
        # A pending question is neither sent nor silently used.
        d.type("askbox", pack["ask"][0])
        typed = wire(d, "just-read")
        rows.append(inspect(d, root, lang + "-typed", typed, expected=digital))
        if lang == "en":
            use["cycle"] = cycle(d, typed, root)
        for name, value in (
            ("packet", digital),
            ("ids", typed["strips"]["answer"]["addresses"]),
            ("picture", raw),
        ):
            if name == "ids":
                d.click("clear")
                d.type("paper", value, True)
            else:
                start(d, room.KEY, value)
            r = wire(d)
            image = name == "picture"
            rows.append(
                inspect(
                    d,
                    root,
                    lang + "-" + name,
                    r,
                    expected=None if image else digital,
                    picture=raw if image else None,
                    reference=script if image else None,
                    save=image,
                )
            )
        if lang == "en":
            use["unique"] = singleton(d, r)
        pair = d.down("双层字形 · EQR" if lang == "zh" else "Both views · EQR")
        before = rows[-1]
        both = paired_stream.parts(pair)
        assert [c.digest(x) for x in both] == [before["observed"], before["proposed"]]
        (root / (lang + "-picture.eqr")).write_bytes(pair)
        d.click("clear")
        d.box("model").select_option(room.KEY)
        d.attach("paper", pair, "eqr")
        paired = wire(d)
        rows.append(inspect(d, root, lang + "-paired", paired, reference=script))
        for field in ("observed", "proposed", "letters", "edits", "altered"):
            assert rows[-1][field] == before[field]
        assert rows[-1]["input"] == "paired"
        assert d.down("双层字形 · EQR" if lang == "zh" else "Both views · EQR") == pair
        d.click("usepage")
        assert d.box("model").input_value() == "unified"
        d.type("askbox", pack["ask"][0])
        included = paper.wire(d)["result"]
        record = quoted(d, root, lang + "-after", included)
        assert rows[-1]["proposed"] == record["cells"]["page"]
        use[lang] = record
        # Reopen both layers in the main reader. Its decision must be
        # unchanged. Quote evidence now has to come from the first layer.
        d.click("clear")
        d.box("model").select_option("unified")
        d.attach("paper", pair, "eqr")
        d.type("askbox", pack["ask"][0])
        reading = paper.wire(d)["result"]
        seen = quoted(d, root, lang + "-both", reading)
        assert (
            reading["input"] == "paired"
            and reading["locations"] == included["locations"]
        )
        assert seen["cells"]["answer"] == record["cells"]["answer"]
        assert seen["cells"]["page"] == before["observed"]
        assert seen["cells"].get("view", before["observed"]) == before["proposed"]
        assert reading["changed"] == paired["changed"]
        saved, steps = unpack(reading)
        for i, spot in enumerate(reading["locations"]):
            left, right = spot["start"], spot["stop"]
            raw_cells = steps["page"].cells[left:right]
            proposed_cells = steps.get("view", steps["page"]).cells[left:right]
            field = "original" if spot["kind"] == "quote" else "operand" + str(i + 1)
            if raw_cells != proposed_cells:
                assert steps[field].cells == raw_cells
        seen["locations"] = reading["locations"]
        for key in ("answer", "question", "original", "operand1", "operand2"):
            if key not in steps:
                continue
            for label, ext in (("packet", "eqg"), ("png", "png")):
                blob = saved[reading["strips"][key][label]]
                (root / f"{lang}-both-{key}.{ext}").write_bytes(blob)
        use[lang + "_both"] = seen
        # Compare asking directly, keeping the original uncut page and question.
        start(d, "unified", raw)
        source(d, "askbox", q)
        direct = paper.wire(d)["result"]
        use[lang + "_direct"] = quoted(d, None, lang + "-direct", direct)
        sheet = d.down("EQG")
        assert c.digest(sheet) == use[lang + "_direct"]["cells"]["answer"]
        with d.tab.expect_download() as e:
            d.click("paragraph-save")
        page = e.value.path().read_bytes()
        start(d, room.KEY, page)
        restored = wire(d)
        rows.append(inspect(d, root, lang + "-paragraph", restored, expected=sheet))
        assert restored["reopened"]["page"] == len(link.marks(sheet, 4096))
    start(d, room.KEY, CALLIGRAPHY.read_bytes())
    r = wire(d)
    rows.append(
        inspect(
            d,
            root,
            "brush",
            r,
            picture=CALLIGRAPHY.read_bytes(),
            reference=second.printed(),
            save=True,
        )
    )
    d.click("ask-now")
    assert d.box("model").input_value() == "unified"
    d.box("model").select_option("glance")
    assert d.box("askbox").is_visible()
    expected = c.BASE / "local-glance/reader/desktop/long"
    for n, title in enumerate(("first", "second")):
        q, stats = second.sheets.paint(second.ASK[n], "basic")
        assert not stats["missing"]
        source(d, "askbox", q)
        item = paper.wire(d)["result"]
        assert item["offered_previous"] == bool(n)
        rec = quoted(d, None, "glance-" + title, item)
        assert c.sha(expected / (title + ".eqg")) == rec["cells"]["answer"]
        use["glance_" + title] = rec
    start(d, room.KEY, DRAWINGS.read_bytes())
    art = wire(d)
    rows.append(
        inspect(d, root, "drawings", art, expected=DRAWINGS.read_bytes(), save=True)
    )
    assert rows[-1]["unidentified"] == 2
    paper.settings(d, "en")
    use["books"] = two.inspect(
        d, "books", (books["first"][0], books["second"], books["questions"][0])
    )
    assert use["books"]["handoff"]["steps"] == 2
    return dict(rows=rows, reuse=use)


def exercise(browser, phone, folder, docs, books):
    d = Probe(browser, False, phone)
    d.tab.set_default_timeout(13000)
    folder.mkdir()
    try:
        return run(d, folder, docs, books)
    except BaseException:
        d.tab.screenshot(path=folder / "failure.png")
        print(d.errors[:2], d.box("warning").inner_text(), flush=True)
        raise
    finally:
        d.close()


def main(pid, tag):
    assert __debug__ and tag.isalnum()
    start = perf_counter()
    t = c.start()
    c0 = c.cost(t)
    assert int(c0["memory.max"]) <= 10 << 30 and c0["memory.swap.max"] == "0"
    original = information(pid)
    assert original["memory.max"] <= 10 << 30
    files = sources()
    root = WORK / tag
    root.mkdir(parents=True, mode=0o700)
    docs = first()
    assert list(docs) == ["en", "zh"]
    books = c.read(two.ROOT / "books.json", two.BOOK)
    results = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for device in ("desktop", "phone"):
                results[device] = exercise(
                    browser, device == "phone", root / device, docs, books
                )
        finally:
            browser.close()
    for one, other in zip(*(x["rows"] for x in results.values()), strict=True):
        for key in (
            "name",
            "observed",
            "proposed",
            "coverage",
            "edits",
            "unidentified",
        ):
            assert one[key] == other[key]
    for k, v in results["desktop"]["reuse"].items():
        u = results["phone"]["reuse"][k]
        if isinstance(v, dict) and "cells" in v:
            assert v["cells"] == u["cells"] and v["receipt"] == u["receipt"]
        else:
            assert v == u
    c.verify(files)
    digests = {
        p.relative_to(root).as_posix(): c.sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    assert sum((root / key).stat().st_size for key in digests) < 256 << 20
    assert perf_counter() - start < 1800
    report = dict(
        verified=True,
        initial=original,
        terminal=information(pid),
        bindings=files,
        files=digests,
        results=results,
        cost=c.cost(t),
    )
    print(c.save(root / "result.json", report))


if __name__ == "__main__":
    main(*sys.argv[1:])
