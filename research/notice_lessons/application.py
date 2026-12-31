"""Reopen the first registered policy requests and an author note in the application."""

from io import BytesIO
from pathlib import Path
import os
import sys
import re
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from research.visual_desk.browser import Probe, information, unpack
from research.visual_desk.held import source, start
from research.answer_transfer.printer import Typesetter
from equisymbol import linked_question as link
from equisymbol.day.quotation import KEY
from . import study as s, emit, freeze
from .study import c

DESIGN = "94b9807e043da14f48d2620e0cf1fba271271c252cceb595a7cea23b8cb0c61a"
UI = Path("equisymbol/day")


def cases(pin):
    check = s.read("check", pin)
    assert check["verified"]
    result = s.read("result", check["result"])
    doc, source = freeze.confirm(result["freeze"])
    small = s.read("small", doc["bindings"][str(s.path("small"))])
    labels = list(s.rows(source, "keys.gz"))
    pages = list(s.rows(source, "inputs.gz"))

    def long(k):
        return min(j - i for i, j in k["spans"]) > 96

    chosen = [
        0,
        next(k["i"] for k in labels if long(k)),
        next(k["i"] for k in labels if not k["seen"] and long(k)),
    ]
    predictions = {}
    for row in s.rows(doc, "predictions.gz"):
        if row["i"] in chosen:
            predictions[row["view"], row["i"]] = row
    items = []
    with ZipFile(s.file(source, "inputs.zip")) as images:
        for name, i in zip(("first", "long", "unseen"), chosen, strict=True):
            for kind in s.VIEWS:
                u = pages[i]
                row = predictions[kind, i]
                assert u["id"] == row["id"]
                pair = emit.inputs(u, images, kind)
                items.append((name + "-" + kind, i, pair, row))
    return small["release"], items


def article():
    plan = c.check(s.A / "application.md", DESIGN).read_text()
    (paragraph,) = re.findall(r"^> (.*)$", plan, re.M)
    prompts = re.findall(r"^\d\. (.*)$", plan, re.M)
    assert len(prompts) == 2
    press = Typesetter("en")

    def image(txt):
        target = BytesIO()
        im, _ = press.print(txt)
        im.save(target, format="PNG")
        return target.getvalue()

    for i, q in enumerate(prompts, 1):
        for key, pair in (
            ("text", (paragraph, q)),
            ("photo", (image(paragraph), image(q))),
            (
                "glyph",
                (link.packet(link.marks(paragraph, 4096)), link.packet(link.marks(q))),
            ),
        ):
            yield f"note-{i}-{key}", None, pair, None


def delivery(probe, folder, case, page, q, pin):
    start(probe, KEY, page)
    source(probe, "askbox", q)
    reply, metrics = probe.send(case, folder)
    assert reply["action"] == "quote" and not reply["offered_previous"]
    assert reply["release"] == pin
    data, ink = unpack(reply)
    p = reply["strips"]["answer"]
    raw = probe.down("EQG")
    im = probe.down("PNG")
    assert data[p["packet"]] == raw and data[p["png"]] == im
    assert link.marks(raw, 4096) == ink["answer"]
    (loc,) = reply["locations"]
    marks = reply["strips"]
    val = {
        k: metrics[k]
        for k in [
            "name",
            "channel",
            "answer",
            "answer_png",
            "page",
            "question",
            "marks",
            "packets",
            "warm_s",
            "restore_s",
            "seconds",
        ]
    }
    val.update(
        original=marks["original"]["packet"],
        length=p["marks"],
        start=loc["start"],
        stop=loc["stop"],
    )
    return val, raw


def run(probe, cases, pin, folder):
    folder.mkdir()
    if probe.box("window").get_attribute("lang") != "en":
        probe.click("lang")
    assert probe.box("model").input_value() == KEY
    rows = {}
    for key, i, pair, row in cases:
        print(folder.name, key, flush=True)
        if row is not None and row["status"] != "ok":
            rows[key] = dict(i=i, unread=row["status"])
            continue
        page, q = pair
        info, raw = delivery(probe, folder, key, page, q, pin)
        rows[key] = info
        if row is not None:
            ref = row["arms"]["small"]
            info.update(
                i=i,
                id=row["id"],
                match=info["answer"] == ref["answer"]
                and info["original"] == ref["source"]
                and (info["start"], info["stop"]) == (ref["start"], ref["stop"]),
            )
        else:
            probe.snap(folder / (key + ".png"))
            if key.endswith("-photo"):
                second, _ = delivery(probe, folder, key + "-reused", raw, q, pin)
                assert second["page"] == info["answer"]
                rows[key + "-reused"] = second
    return rows


def main(pid, pin, tag):
    assert tag.isalnum()
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 7 << 30
    init = information(pid)
    assert init["memory.max"] <= 8 << 30
    root = s.W / ("app-" + tag)
    root.mkdir()
    b = c.pins(
        [
            s.A / "application.md",
            s.path("check"),
            s.R / "application.py",
            s.R / "emit.py",
            s.R / "freeze.py",
            "research/visual_desk/browser.py",
            "research/visual_desk/held.py",
            "research/answer_transfer/printer.py",
            "tools/ilm-course",
            *s.code(),
            *(
                UI / (k + ".py")
                for k in ("quotation", "workbook", "questions", "server", "visual")
            ),
            *(
                UI / "static" / (k + "." + e)
                for k in ("lens", "composer")
                for e in ("js", "css", "html")
            ),
        ]
    )
    release, items = cases(pin)
    items.extend(article())
    rows = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for medium in ("desktop", "phone"):
                probe = Probe(browser, False, medium == "phone")
                try:
                    rows[medium] = run(probe, items, release, root / medium)
                finally:
                    probe.close()
        finally:
            browser.close()

    def fixed(items):
        return {
            k: {
                n: z
                for n, z in r.items()
                if n not in ("seconds", "warm_s", "restore_s")
            }
            for k, r in items.items()
        }

    assert fixed(rows["desktop"]) == fixed(rows["phone"])
    found = [
        v.get("match", False)
        for k, v in rows["desktop"].items()
        if not k.startswith("note-")
    ]
    assert len(found) == 6
    c.verify(b)
    data = dict(
        bindings=b,
        check=pin,
        release=release,
        tag=tag,
        rows=rows,
        matched=sum(found),
        possible=len(found),
        before=init,
        after=information(pid),
        cost=c.cost(t),
        verified=True,
        local={
            str(f.relative_to(root)): c.sha(f) for f in root.rglob("*") if f.is_file()
        },
    )
    print(c.save(root / "result.json", data), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
