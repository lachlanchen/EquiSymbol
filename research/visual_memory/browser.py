"""Reopen a real third-turn bookmark in a new browser context, between device sizes."""

from base64 import b64decode
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
from research.visual_desk.browser import Probe, ROOT, information, sha
from . import requests as run
from .study import c
from . import study as s
from equisymbol.day import workbook_models as models


def client(browser, image, phone, bookmark=None):
    v = Probe(browser, False, phone)
    v.box("model").select_option("english")
    v.attach("paper", image, "png")
    if bookmark is not None:
        v.box("memoryfile").set_input_files(
            dict(
                name="earlier.eqm", mimeType="application/octet-stream", buffer=bookmark
            )
        )
        v.box("last").filter(has_text="earlier.eqm").wait_for()
        assert v.box("follow").is_checked()
    return v


def display(v, q, item, dest):
    i = item["order"]
    v.type("askbox", q)
    if i:
        v.box("follow").check()
    result, info = v.send("q" + str(i), dest)
    assert result["offered_previous"] == (i > 0)
    reference = item["compact" if models.FOCUS["compact"] else "forced"]
    assert run.representation(result) == reference["actual"]
    assert result["memory"] == reference["trace"]
    v.box("focus-panel").wait_for()
    book = v.down("Bookmark")
    assert run.m.load_bytes(book) == result["bookmark"]
    focus = v.down("Focus PNG")
    assert focus == b64decode(result["bookmark"]["focus"])
    v.click("toPeak")
    v.box("focus-panel").scroll_into_view_if_needed()
    v.check()
    root = dest / ("q" + str(i))
    (root / "memory.eqm").write_bytes(book)
    (root / "focus.png").write_bytes(focus)
    v.tab.screenshot(path=root / "attention.png")
    return book, dict(
        **info,
        route=result["memory"]["route"],
        book=run.m.digest(book),
        transfer=len(book),
        raster=len(focus),
        focus=run.m.digest(focus),
        mobile=v.phone,
    )


def main(pid, pin, tag):
    receipt = s.read(run.STAGE, pin)
    assert receipt["verified"] and models.FOCUS["verification"] == pin
    assert (
        models.FOCUS["compact"] == receipt["eligible"]
        and models.REUSE == receipt["reuse"]
    )
    ledger = list(c.consume(s.W / run.LEDGER, receipt["files"][run.LEDGER]))
    assert run.summary(ledger) == receipt["results"]
    for idx, image, queries in run.load_rows():
        items = [r for r in ledger if r["index"] == idx]
        if len(items) == 6 and all("target" in t for t in items):
            break
    else:
        raise ValueError("No complete six-question page in this sample")
    assert all(t["page_sha"] == run.m.digest(image) for t in items)
    paths = [
        Path(__file__),
        Path("research/visual_desk/browser.py"),
        Path("equisymbol/day/workbook_models.py"),
        *[Path("equisymbol/day/static/lens." + ext) for ext in ("css", "html", "js")],
    ]
    base = information(pid)
    folder = ROOT / tag
    folder.mkdir(mode=0o700, exist_ok=False)
    rows = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for phone in (False, True):
                dest = folder / ("phone" if phone else "desktop")
                dest.mkdir()
                previous = None
                v = client(browser, image, phone)
                for i, (q, item) in enumerate(zip(queries, items, strict=True)):
                    assert item["order"] == i
                    if i == 3:
                        v.close()
                        v = client(browser, image, not phone, previous)
                    previous, row = display(v, q, item, dest)
                    rows.append(row)
                v.close()
        finally:
            browser.close()
    assert len(rows) == 12 and all(
        rows[i]["book"] == rows[i + 6]["book"] for i in range(6)
    )
    outcome = dict(
        application=pin,
        before=base,
        after=information(pid),
        rows=rows,
        verified=len(rows),
        source_index=idx,
        bindings={str(p): sha(p) for p in paths},
    )
    (folder / "result.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(idx, len(rows), sha(folder / "result.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
