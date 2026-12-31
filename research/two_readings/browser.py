"""Open the two pages through the native desktop and compare the glyphs at both stops."""

from __future__ import annotations
from itertools import islice
from pathlib import Path
import sys
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

from equisymbol.day import across as desk
from equisymbol import linked_question as link
from research.carried_answer import study as first
from research.crossed_lessons import study as later
from research.answer_bridge import emit
from research.visual_reading.reserve import Print, encode
from research.visual_desk.browser import Probe, information, unpack
from research.visual_desk.held import source, start
from research.paragraph_png import browser
from research.paragraph_png.pages import begin, c, readback

NAME = "two-readings"
ROOT = c.BASE / NAME
LOCAL = c.HOME / NAME
BOOK = "73d76e6c66599626c22952bdb59d265deb9152c0bc512b69db47af75e2fa6383"
PLAN = "8653d045f6c2c4aa1e5cbd8d08740250b26f6044839ead8abf06286a2a4e54ad"


def select(kind, pin):
    from research.carried_answer import population as data

    assert kind in (first.NAME, later.NAME)
    s = later if kind == later.NAME else first
    checked = s.read("check", pin)
    scored = s.read("result", checked["result"])
    sealed = s.read("freeze", scored["freeze"])
    frozen = s.read("read", sealed["read"])
    panel = s.read("population", frozen["population"])
    assert panel["qualification"] and sealed["verified"] and checked["verified"]
    if s is first:
        arm = "carry"
        assert pin == desk.PROOF
    else:
        arm = scored["gates"]["selected"]
        if arm != "incoming":
            assert pin == desk.PROOF
    assert desk.PIN == (
        later.PIN if arm == "incoming" else frozen["files"][arm + ".json"]
    )
    c.check(desk.INDEX, desk.PIN)
    inputs = list(islice(s.rows(panel, data.DEV), 8))
    outputs = list(islice(s.rows(frozen, emit.LOG), 8))
    assert len(inputs) == len(outputs) == 8
    chosen = []
    with ZipFile(s.file(panel, data.MEDIA)) as archive:
        for i, (r, ref) in enumerate(zip(inputs, outputs, strict=True)):
            assert ref["view"] == "pictured" and ref["cohort"] == "wiki"
            assert ref["i"] == r["i"] == i and ref["id"] == r["id"]
            fields = tuple(
                emit.payload(r, archive, k, ref["view"])
                for k in ("first", "second", "whole")
            )
            chosen.append((fields, {k: ref["rows"][k][arm] for k in ("first", "via")}))
    return (
        chosen,
        arm,
        c.pins(
            [s.path(k) for k in ("check", "result", "freeze", "read", "population")]
        ),
    )


def check(ref, r):
    strips = r["strips"]
    assert strips["page"]["packet"] == ref["page"]
    assert strips.get("view", strips["page"])["packet"] == ref["proposed"]
    assert strips["question"]["packet"] == ref["prompt"]
    assert strips["question"]["marks"] == ref["prompt_length"]
    assert strips["page"]["marks"] == ref["length"]
    expected = ref["event"]["response"]
    if expected is None:
        assert (
            r["action"] == "declined" and "answer" not in strips and not r["locations"]
        )
        return
    assert expected["operation"] == r["action"]
    assert expected["output"]["packet"] == strips["answer"]["packet"]
    assert [(x["start"], x["stop"]) for x in r["locations"]] == [
        (x["start"], x["stop"]) for x in expected["operands"]
    ]


def review(d, r, tag, save=None):
    assert r["native"] and r["release"] == desk.PIN
    blobs, ink = unpack(r)
    btn = d.box(tag + "-reply")
    assert btn.get_attribute("aria-pressed") == "true"
    d.box("overlay").wait_for()
    d.check()
    d.box("plane").select_option("page")
    d.box("export").select_option("page")
    assert d.down("EQG") == blobs[r["strips"]["page"]["packet"]]
    d.box("export").select_option("question")
    assert d.down("EQG") == blobs[r["strips"]["question"]["packet"]]
    pins = {k: v["packet"] for k, v in r["strips"].items()}
    if "answer" not in pins:
        assert r["action"] == "declined"
        assert not btn.locator("img").count()
    else:
        d.box("export").select_option("answer")
        packet = d.down("EQG")
        assert packet == blobs[pins["answer"]]
        grid = blobs[r["strips"]["answer"]["png"]]
        assert d.down("PNG") == grid
        from base64 import b64decode

        btn.locator("img").evaluate("e=>e.decode()")
        assert grid == b64decode(
            btn.locator("img").evaluate("e=>e.src.split(',')[1]"), validate=True
        )
        options = r["paragraphs"]
        for key in options.values():
            readback(blobs[key], packet, ink["answer"])
        img = browser.screen(d)
        assert img == blobs[options.get("8" if d.phone else "14", options["14"])]
        if save is not None:
            (save / (tag + ".eqg")).write_bytes(packet)
            (save / (tag + "-answer.png")).write_bytes(grid)
            (save / (tag + "-paragraph.png")).write_bytes(blobs[options["14"]])
    if save is not None:
        d.snap(save / (tag + ".png"))
    return dict(
        packets=pins,
        locations=r["locations"],
        action=r["action"],
        text=None if save is None else r["strips"].get("answer", {}).get("text"),
    )


def inspect(d, key, values, expected=None, save=None):
    a, b, q = values
    print(key, flush=True)
    if save is not None:
        save.mkdir()
    start(d, "across", a)
    source(d, "second-source", b)
    source(d, "askbox", q)
    response = browser.wire(d)
    assert "result" in response, response.get("error")
    r = response["result"]
    d.box("two-stops").wait_for()
    x = r.get("earlier", r)
    h = r["handoff"]
    if expected:
        check(expected["first"], x)
    if h["steps"] == 2:
        assert h["status"] == "sent"
        if expected:
            check(expected["via"], r)
            ref = expected["via"]
            assert h["submitted"] == ref["submitted"] and h["strip"] == ref["bridge"]
            assert [h["start"], h["stop"]] == ref["interval"]
        # Reassemble the actual glyphs independently of the client's validated pointer.
        _, before = unpack(x)
        _, after = unpack(r)
        assert after["question"].cells == (
            before["answer"].cells + link.marks(" ").cells + before["question"].cells
        )
        d.click("first-reply")
    else:
        assert "earlier" not in r and h["steps"] == 1
        assert not d.box("second-reply").count()
        if expected:
            assert (
                expected["via"]["error"]
                == {"full": "insertion", "declined": "no_bridge"}[h["status"]]
            )
    first_step = review(d, x, "first", save)
    final = None
    if h["steps"] == 2:
        d.click("second-reply")
        final = review(d, r, "second", save)
    return dict(first=first_step, final=final, handoff=h)


def exercise(d, cases, panel, folder):
    assert d.box("model").input_value() == "across"
    browser.settings(d, "en")
    assert d.box("paper textarea").get_attribute("aria-label") == "Page 1"
    assert d.box("second-source textarea").get_attribute("aria-label") == "Page 2"
    d.box("model").select_option("unified")
    assert d.box("second-panel").is_hidden()
    assert d.box("paper textarea").get_attribute("aria-label") != "Page 1"
    d.box("model").select_option("across")
    assert d.box("paper textarea").get_attribute("aria-label") == "Page 1"
    assert (
        d.box("paper .filebar button")
        .first.get_attribute("aria-label")
        .startswith("Page 1")
    )
    assert (
        d.box("second-source .filebar button")
        .first.get_attribute("aria-label")
        .startswith("Page 2")
    )
    out = {}
    font = Print("en")
    for j in range(2):
        words = (cases["first"][j], cases["second"], cases["questions"][j])

        def photo(x):
            sheet, where = font.print(x)
            assert len(x) == len(where)
            return encode(sheet, "clean")

        for k, encode_field in (
            ("type", str),
            ("print", photo),
            ("ink", lambda x: link.packet(link.marks(x))),
        ):
            key = k + str(j)
            fields = tuple(map(encode_field, words))
            r = inspect(d, key, fields, save=folder / key)
            out[key] = r
            if k == "print":
                for name, raw in zip(
                    ("page-1", "page-2", "question"), fields, strict=True
                ):
                    (folder / key / (name + ".png")).write_bytes(raw)
        assert out["type" + str(j)] == out["ink" + str(j)]
    browser.settings(d, "zh")
    for j, (fields, expected) in enumerate(panel):
        key = "held" + str(j)
        out[key] = inspect(d, key, fields, expected=expected)
    return out


def main(pid, kind, pin, tag):
    assert tag.isalnum()
    t, bindings = begin()
    initial = information(pid)
    assert initial["memory.max"] <= 10 << 30
    c.check(ROOT / "protocol.md", PLAN)
    cases = c.read(ROOT / "books.json", BOOK)
    panel, arm, auth = select(kind, pin)
    folder = LOCAL / tag
    folder.mkdir(parents=True)
    ui = Path("equisymbol/day")
    bindings.update(auth)
    bindings.update(
        c.pins(
            [
                ROOT / "protocol.md",
                ROOT / "books.json",
                "tools/ilm-across",
                "research/two_readings/browser.py",
                "research/paragraph_png/browser.py",
                "research/visual_desk/held.py",
                "research/visual_desk/browser.py",
                "research/visual_reading/reserve.py",
                "research/answer_bridge/emit.py",
                "equisymbol/carried_question.py",
                "equisymbol/linked_question.py",
                "equisymbol/responsive_page.py",
                *[
                    ui / (name + ".py")
                    for name in (
                        "workbook",
                        "across",
                        "paragraphs",
                        "questions",
                        "visual",
                        "server",
                        "unified_answers",
                    )
                ],
                *[
                    ui / "static" / (f + "." + ext)
                    for f in ("lens", "composer", "paragraphs", "across")
                    for ext in ("css", "js")
                ],
                ui / "static/lens.html",
                ui / "static/composer.html",
            ]
        )
    )
    answers = {}
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for name in ("desktop", "phone"):
                dev = folder / name
                dev.mkdir()
                client = Probe(app, False, name == "phone")
                try:
                    answers[name] = exercise(client, cases, panel, dev)
                finally:
                    client.close()
        finally:
            app.close()
    assert answers["desktop"] == answers["phone"]
    c.verify(bindings)
    final = information(pid)
    files = {
        str(f.relative_to(folder)): c.sha(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file()
    }
    assert not any("held" in name for name in files)
    cost = c.cost(t)
    assert cost["wall_s"] < 3600 and cost["memory.swap.peak"] == "0"
    digest = c.save(
        folder / "result.json",
        dict(
            verified=True,
            bindings=bindings,
            study=kind,
            arm=arm,
            release=desk.PIN,
            proof=desk.PROOF,
            devices=answers,
            files=files,
            cost=cost,
            server=[initial, final],
        ),
    )
    print(tag, digest, len(files), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
