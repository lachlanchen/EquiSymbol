"""Real terminal and unedited browser page, address book, evidence and originals."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright, expect

from radial.stream_nom_page import joint
from radial.stream_exchange import loads
from research.check_stream_absent_browser import HOOK, URL, download, fingerprint
from research.emit_stream_inline import cpu, receipt
from research.stream_nom_type import PUB, PRIVATE
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research import emit_stream_nom_reader as comparison

PANEL = PUB / "browser.json"
SOURCE = PRIVATE.parent / "context/workbench/sheet.png"
SHEET = "59f84afc2991f322c6c0379b0b94abf9bf8427d89295d1e10cc793aa36b8ffcd"


def program(src, dest, pin):
    t = perf_counter()
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "radial.stream_nom_page",
            str(src),
            "--out",
            str(dest),
            "--verified",
            pin,
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        check=True,
        capture_output=True,
        text=True,
    )
    seconds = perf_counter() - t
    if run.stderr:
        print(run.stderr[:320])
    return (
        (dest / "page.eqg").read_bytes(),
        (dest / "ink.html").read_bytes(),
        read(dest / "readings.json"),
        seconds,
    )


def validate_html(data, cells):
    assert b"<script" not in data and b"default-src 'none'" in data
    parts = re.findall(rb'<img alt="[0-9]+" src="data:image/png;base64,([^"]+)"', data)
    for piece, g in zip(parts, cells.cells, strict=True):
        with Image.open(BytesIO(b64decode(piece, validate=True))) as im:
            assert im.size == (g.width, g.height) and im.mode == "RGBA" and im.tobytes() == g.rgba
    return len(parts)


def expect_event(pg, action):
    return pg.expect_response(
        lambda r: r.url == URL + "/api/glyph" and r.request.post_data_json["op"] == action
    )


def browser(pg, pin, marks, packet, w, seq):
    with expect_event(pg, "layout") as event:
        pg.goto(URL + "/pages")
    page = event.value.json()
    assert (
        page["readings"] == marks
        and page["readings"]["release"] == pin
        and b64decode(page["page"]["eqg"]) == packet
    )
    n = len(marks["rows"])
    ready = pg.locator("#getPage")
    expect(ready).to_be_enabled(timeout=30000)
    expect(pg.locator("#nom-summary")).to_be_visible()
    expect(pg.locator("#strip .possible")).to_have_count(n)
    assert pg.locator("#nom-show").is_checked() == marks["allow_selective"]
    pg.locator("#nom-show").uncheck()
    expect(pg.locator("#strip .possible:visible")).to_have_count(0)
    pg.locator("#nom-show").check()
    pred = pg.locator("#strip .possible")
    assert pred.all_text_contents() == [v or "–" for v in marks["suggested"]]
    pg.locator("#nom-weak").check()
    assert pred.all_text_contents() == marks["candidates"]
    assert pg.evaluate("document.body.scrollWidth <= innerWidth")
    pg.set_viewport_size({"width": 390, "height": 848})
    assert pg.evaluate("document.body.scrollWidth <= innerWidth")
    pg.set_viewport_size({"width": 1290, "height": 860})
    same = download(pg, "getPage", "page.eqg")
    assert packet == same
    pg.evaluate("window.saved=null")
    with expect_event(pg, "ink-paper"):
        pg.locator("#nom-export").click()
    expect(ready).to_be_enabled(timeout=30000)
    name, out = pg.evaluate("window.saved")
    assert name == "ink.html"
    paper = bytes(out)
    validate_html(paper, w.read(loads(packet, w)).cells)
    expect(ready).to_be_enabled()
    with expect_event(pg, "layout") as event:
        pg.locator("#sheet").set_input_files(
            dict(name="page.eqg", mimeType="application/octet-stream", buffer=same)
        )
    restored = event.value.json()
    assert restored["readings"] == marks and restored["page"]["fingerprint"] == marks["source"]
    expect(ready).to_be_enabled()
    assert packet == download(pg, "getPage", "page.eqg")
    alt = pg.context.new_page()
    alt.set_content(paper.decode())
    expect(alt.locator("figure img")).to_have_count(n)
    assert alt.locator("#word").is_checked() == marks["allow_selective"]
    if marks["allow_selective"]:
        expect(alt.locator("figcaption span:visible")).to_have_count(sum(marks["mask"]))
    alt.locator("#word").check()
    alt.locator("#weak").check()
    expect(alt.locator("figcaption span:visible")).to_have_count(n)
    assert alt.locator("figcaption span").all_text_contents() == marks["candidates"]
    alt.locator("#word").uncheck()
    expect(alt.locator("figcaption:visible")).to_have_count(0)
    assert alt.evaluate("Array.from(document.images).every(x=>x.complete && x.naturalWidth>0)")
    alt.close()
    return dict(
        stream=fingerprint(same),
        document=fingerprint(paper),
        same_export=paper == seq,
        columns=len(set(d["column"] for d in page["boxes"])),
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    rec = PUB / "recount.json"
    if not __debug__ or sha(SOURCE) != SHEET:
        raise ValueError("unaligned deployment")
    masks = None
    if sha(rec) == pin:
        report = read(rec)
        assert report["offer"] and sha(comparison.FREEZE) == report["freeze"]
        f = read(comparison.FREEZE)
        arm_label = f["arm"]
        ledger = comparison.ROWS
        dest = PANEL
    else:
        from research import emit_stream_nom_adaptation as adapted

        path = adapted.PUBLIC / "recount.json"
        stamp = path.parent / "confidence/verification.json"
        if stamp.exists() and pin and sha(stamp) == pin:
            from research.calibrate_stream_nom_confidence import DISPLAY, SEAL

            review = read(stamp)
            assert (
                review["authorized"] and sha(path) == review["prior"] and sha(SEAL) == review["freeze"]
            )
            masks = {
                p["source"]: p["shown"]["primary"] for p in load_rows(DISPLAY, read(SEAL)["decisions"])
            }
            assert len(masks) == 112
        else:
            assert pin and sha(path) == pin
        report = read(path)
        assert report["prefer"] and sha(adapted.SEAL) == report["source"]
        f = read(adapted.SEAL)
        arm_label = "trained"
        ledger = adapted.LEDGER
        dest = (stamp if masks else path).with_name(PANEL.name)
    assert not dest.exists()
    w = joint()
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        folder = Path(tmp)
        raw, seq, record, seconds = program(SOURCE, folder / "whole", pin)
        packet, repeat, r2, duration = program(folder / "whole/page.eqg", folder / "wire", pin)
        assert (raw, seq) == (packet, repeat)
        del record["boxes"], r2["boxes"]
        assert record == r2
        seen = w.read(loads(raw, w)).cells
        n = validate_html(seq, seen)
        assert n == len(seen) > 0
        previous = next(z for z in load_rows(ledger, f["emissions"]) if z["visual"] == seen.fingerprint)
        arm = previous["arms"][arm_label]
        assert (
            "".join(record["candidates"]) == arm["text"]
            and record["mask"] == (masks[previous["source"]] if masks else arm["mask"])
            and record["allow_selective"] == bool(masks)
            and arm["address"] == record["addresses"]
        )
        with sync_playwright() as p:
            link = p.chromium.connect_over_cdp("http://127.0.0.1:9478")
            ctx = link.new_context(viewport=dict(width=1290, height=860), accept_downloads=False)
            try:
                ctx.add_init_script(HOOK)
                pg = ctx.new_page()
                errors = []
                pg.on("pageerror", lambda err: errors.append(str(err)))
                val = browser(pg, pin, record, packet, w, seq)
                assert not errors and val["same_export"]
            finally:
                ctx.close()
    paths = (
        "stream_nom_projection.py",
        "stream_nom_page.py",
        "stream_nom_learned.py",
        "stream_nom_confidence.py",
        "stream_desk.py",
        "stream_page_desk.py",
        "stream_nom_reader.py",
        "desk/pages.css",
        "desk/pages.html",
        "desk/pages.js",
    )
    write(
        dest,
        dict(
            arm=arm_label,
            verification=pin,
            source=SHEET,
            files={x: sha(Path("radial") / x) for x in paths},
            check=sha(__file__),
            cells=n,
            shown=sum(record["mask"]),
            surface=seen.fingerprint,
            visible=val,
            cli_seconds=[seconds, duration],
            cost=receipt(cg, start),
        ),
    )
    print(sha(dest), n, val["same_export"])


if __name__ == "__main__":
    main(*sys.argv[1:])
